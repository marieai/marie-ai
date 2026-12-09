-- Revisions 106–108 recorded the owner but could not distinguish an HTTP
-- publisher from a workflow or signed provider. A bare native insert also
-- establishes ownership only. Classification always requires explicit evidence.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint
                   WHERE conrelid='{schema}.event_bus_source'::regclass
                     AND conname='event_bus_source_provenance_check') THEN
        IF EXISTS (SELECT FROM pg_attribute
                   WHERE attrelid='{schema}.event_bus_source'::regclass AND attname='producer_kind' AND NOT attisdropped) THEN
            -- An earlier installation defaulted every legacy reservation to
            -- external. Preserve positively classified workflow/webhook rows.
            ALTER TABLE {schema}.event_bus_source DROP CONSTRAINT IF EXISTS event_bus_source_producer_kind_check;
            ALTER TABLE {schema}.event_bus_source ALTER COLUMN producer_kind SET DEFAULT 'unclassified';
            UPDATE {schema}.event_bus_source SET producer_kind='unclassified' WHERE producer_kind='external';
        ELSE
            ALTER TABLE {schema}.event_bus_source ADD COLUMN producer_kind text NOT NULL DEFAULT 'unclassified';
        END IF;
        ALTER TABLE {schema}.event_bus_source ADD CONSTRAINT event_bus_source_provenance_check
            CHECK (producer_kind IN ('unclassified','external','workflow','webhook'));
    END IF;
END $$;

ALTER TABLE {schema}.event_bus_source ALTER COLUMN tenant_id DROP NOT NULL;

-- Keep source identity after a registration is disabled. In particular, an old
-- HTTP grant or archived occurrence must never become an authorized native fact.
CREATE OR REPLACE FUNCTION marie_runtime.reserve_event_source(p_org uuid, p_tenant uuid, p_source text, p_kind text)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF p_source IS NULL OR p_source = '' OR marie_runtime.scheduler_event_source(p_source)
       OR (lower(p_source) LIKE 'urn:marie:webhook:%' AND p_kind <> 'webhook')
       OR p_kind IS NULL OR p_kind NOT IN ('external','workflow','webhook') THEN
        RAISE EXCEPTION 'Reserved or invalid event source' USING ERRCODE='42501';
    END IF;
    INSERT INTO {schema}.event_bus_source(source_digest,source,organization_id,tenant_id,producer_kind)
        VALUES (sha256(convert_to(p_source,'UTF8')),p_source,p_org,p_tenant,p_kind)
        ON CONFLICT (source_digest) DO NOTHING;
    IF NOT EXISTS (SELECT FROM {schema}.event_bus_source
                    WHERE source_digest=sha256(convert_to(p_source,'UTF8')) AND source=p_source
                      AND organization_id=p_org AND (tenant_id IS NULL OR tenant_id=p_tenant) AND producer_kind=p_kind) THEN
        RAISE EXCEPTION 'Event source is already reserved' USING ERRCODE='42501';
    END IF;
END $$;

-- Native appends and HTTP requests acquire the same organization and per-source
-- locks. Only an authorized HTTP request can mark a previously unused URI external.
CREATE OR REPLACE FUNCTION {schema}.event_bus_lock_sources(p_org uuid, p_tenant uuid, sources text[], external_publish boolean)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF sources IS NULL OR cardinality(sources) NOT BETWEEN 1 AND 100 OR
       EXISTS (SELECT FROM unnest(sources) uri WHERE uri IS NULL OR uri='') THEN
        RAISE EXCEPTION 'Expected a batch of 1 to 100 event sources' USING ERRCODE = '22023';
    END IF;
    IF p_org IS NULL OR p_org = '00000000-0000-0000-0000-000000000000'
        OR p_tenant = '00000000-0000-0000-0000-000000000000' THEN
        RAISE EXCEPTION 'An active organization and tenant binding is required' USING ERRCODE = '42501';
    END IF;
    IF external_publish AND EXISTS (SELECT FROM unnest(sources) uri
                 WHERE marie_runtime.scheduler_event_source(uri) OR starts_with(lower(uri),'urn:marie:webhook:')) THEN
        RAISE EXCEPTION 'Reserved event source' USING ERRCODE='42501';
    END IF;
    PERFORM pg_advisory_xact_lock_shared(hashtextextended('event-rule:' || p_org::text, 0));
    PERFORM 1 FROM marie_runtime.organization WHERE id=p_org FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Unknown event organization' USING ERRCODE='42501';
    END IF;
    IF p_tenant IS NOT NULL THEN
        PERFORM 1 FROM marie_runtime.tenant WHERE id=p_tenant AND organization_id=p_org AND
            (status='active' OR (NOT external_publish AND sources <@ ARRAY[
                'urn:marie:suspension:' || p_org::text, 'urn:marie:review:' || p_org::text, 'urn:marie:timer:' || p_org::text,
                'urn:marie:suspension:' || p_org::text || ':' || p_tenant::text,
                'urn:marie:review:' || p_org::text || ':' || p_tenant::text,
                'urn:marie:timer:' || p_org::text || ':' || p_tenant::text])) FOR SHARE;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'An active organization and tenant binding is required' USING ERRCODE='42501';
        END IF;
    END IF;
    INSERT INTO {schema}.event_bus_quota(organization_id) VALUES (p_org) ON CONFLICT DO NOTHING;
    PERFORM 1 FROM {schema}.event_bus_quota WHERE organization_id=p_org FOR UPDATE;
    INSERT INTO {schema}.event_bus_source(source_digest,source,organization_id,tenant_id,producer_kind)
        SELECT DISTINCT sha256(convert_to(uri,'UTF8')), uri COLLATE "C", p_org,
               CASE WHEN external_publish OR starts_with(lower(uri),'urn:marie:tenant:') OR starts_with(lower(uri),'urn:marie:job:') THEN p_tenant END,
               CASE WHEN external_publish THEN 'external' ELSE 'unclassified' END
          FROM unnest(sources) uri ORDER BY 1 ON CONFLICT (source_digest) DO NOTHING;
    IF EXISTS (
        SELECT FROM unnest(sources) uri JOIN {schema}.event_bus_source s ON s.source_digest=sha256(convert_to(uri,'UTF8'))
        WHERE s.source<>(uri COLLATE "C") OR s.organization_id<>p_org OR (s.tenant_id IS NOT NULL AND s.tenant_id IS DISTINCT FROM p_tenant
               AND NOT (p_tenant IS NULL AND NOT external_publish AND s.source=ANY(ARRAY[
                   'urn:marie:suspension:' || p_org::text || ':' || s.tenant_id::text,
                   'urn:marie:review:' || p_org::text || ':' || s.tenant_id::text,
                   'urn:marie:timer:' || p_org::text || ':' || s.tenant_id::text])))
           OR (external_publish AND s.producer_kind<>'external')
    ) THEN
        RAISE EXCEPTION 'CloudEvent source is reserved for another owner or producer' USING ERRCODE='42501';
    END IF;
    IF external_publish THEN
        -- Disablement and admission serialize on the registration row, including
        -- grants minted before the source was disabled.
        PERFORM 1 FROM marie_runtime.event_source_registration r WHERE
            r.organization_id=p_org AND r.kind='external' AND r.source=ANY(sources) ORDER BY r.id FOR SHARE;
        IF EXISTS (SELECT FROM marie_runtime.event_source_registration r WHERE r.organization_id=p_org
            AND r.kind='external' AND r.source=ANY(sources) AND NOT r.enabled) THEN
            RAISE EXCEPTION 'Event source registration is disabled' USING ERRCODE='42501';
        END IF;
    END IF;
END $$;

-- Retain the 106–108 append contract for every native, signed, and SQL producer.
CREATE OR REPLACE FUNCTION {schema}.event_bus_lock_entries(p_org uuid, p_tenant uuid, entries jsonb)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF jsonb_typeof(entries) IS DISTINCT FROM 'array' OR jsonb_array_length(entries) NOT BETWEEN 1 AND 100 THEN
        RAISE EXCEPTION 'Expected a batch of 1 to 100 events' USING ERRCODE = '22023';
    END IF;
    IF EXISTS (SELECT FROM jsonb_array_elements(entries) e WHERE jsonb_typeof(e->'source') IS DISTINCT FROM 'string') THEN
        RAISE EXCEPTION 'A CloudEvent source is required' USING ERRCODE = '22023';
    END IF;
    PERFORM {schema}.event_bus_lock_sources(p_org,p_tenant,ARRAY(SELECT e->>'source' FROM jsonb_array_elements(entries) e),false);
END $$;

-- Only the database owner or a role explicitly granted EXECUTE can adopt.
-- The caller's organization and tenant must match the original reservation.
CREATE OR REPLACE FUNCTION marie_runtime.adopt_legacy_event_source(p_org uuid, p_tenant uuid, p_source text, p_kind text)
RETURNS void LANGUAGE plpgsql AS $$
DECLARE current_kind text;
BEGIN
    IF p_source IS NULL OR p_source='' OR p_kind IS NULL OR p_kind NOT IN ('external','workflow','webhook')
       OR marie_runtime.scheduler_event_source(p_source)
       OR (starts_with(lower(p_source),'urn:marie:webhook:') AND p_kind<>'webhook')
       OR (starts_with(lower(p_source),'urn:marie:tenant:') AND
           NOT starts_with(p_source,'urn:marie:tenant:' || p_tenant::text || ':')) THEN
        RAISE EXCEPTION 'Invalid source classification' USING ERRCODE='42501';
    END IF;
    PERFORM 1 FROM marie_runtime.tenant WHERE id=p_tenant AND organization_id=p_org AND status='active' FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'An active original owner is required' USING ERRCODE='42501';
    END IF;
    SELECT producer_kind INTO current_kind FROM {schema}.event_bus_source
        WHERE source_digest=sha256(convert_to(p_source,'UTF8')) AND source=p_source
          AND organization_id=p_org AND tenant_id=p_tenant FOR UPDATE;
    IF NOT FOUND OR current_kind NOT IN ('unclassified',p_kind) THEN
        RAISE EXCEPTION 'Source unavailable for classification by this owner' USING ERRCODE='42501';
    END IF;
    IF current_kind='unclassified' THEN
        UPDATE {schema}.event_bus_source SET producer_kind=p_kind
            WHERE source_digest=sha256(convert_to(p_source,'UTF8'));
    END IF;
END $$;
REVOKE ALL ON FUNCTION marie_runtime.adopt_legacy_event_source(uuid,uuid,text,text) FROM PUBLIC;

CREATE TABLE IF NOT EXISTS marie_runtime.event_source_registration (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL,
    legacy_use_scope jsonb,
    alias text NOT NULL CHECK (alias ~ '^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$'),
    kind text NOT NULL CHECK (kind IN ('external','workflow','webhook')),
    source text COLLATE "C" NOT NULL CHECK (source <> ''),
    spec jsonb NOT NULL CHECK (jsonb_typeof(spec)='object'),
    signing_ciphertext bytea,
    enabled boolean NOT NULL DEFAULT true,
    self_service boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((signing_ciphertext IS NOT NULL) = (kind = 'webhook')),
    CHECK (self_service OR lower(source) NOT LIKE 'urn:marie:webhook:%')
);
DROP TRIGGER IF EXISTS guard_event_source_registration ON marie_runtime.event_source_registration;
ALTER TABLE marie_runtime.event_source_registration ADD COLUMN IF NOT EXISTS legacy_use_scope jsonb;
DO $$ BEGIN
    IF EXISTS (SELECT FROM pg_attribute WHERE attrelid='marie_runtime.event_source_registration'::regclass
               AND attname='tenant_id' AND NOT attisdropped) THEN
        UPDATE marie_runtime.event_source_registration SET legacy_use_scope=
            jsonb_strip_nulls(jsonb_build_object('tenant_id',tenant_id,'workspace_id',workspace_id));
        ALTER TABLE marie_runtime.event_source_registration DROP COLUMN tenant_id, DROP COLUMN workspace_id;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='marie_runtime.event_source_registration'::regclass
                   AND conname='event_source_registration_organization_fk') THEN
        ALTER TABLE marie_runtime.event_source_registration ADD CONSTRAINT event_source_registration_organization_fk
            FOREIGN KEY (organization_id) REFERENCES marie_runtime.organization(id) ON DELETE CASCADE;
    END IF;
END $$;
ALTER TABLE marie_runtime.event_source_registration
    DROP CONSTRAINT IF EXISTS event_source_registration_kind_check,
    ADD CONSTRAINT event_source_registration_kind_check CHECK (kind IN ('external','workflow','webhook')),
    DROP CONSTRAINT IF EXISTS event_source_self_service_owner,
    ADD CONSTRAINT event_source_self_service_owner CHECK (NOT self_service OR (
        kind='webhook' AND NOT coalesce(legacy_use_scope ? 'workspace_id', false)
        AND source='urn:marie:webhook:' || coalesce(legacy_use_scope->>'tenant_id',organization_id::text) || ':' || alias));
CREATE UNIQUE INDEX IF NOT EXISTS event_source_org_alias ON marie_runtime.event_source_registration
    (organization_id, alias) WHERE legacy_use_scope IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS event_source_private_alias ON marie_runtime.event_source_registration
    (organization_id, kind, alias, (legacy_use_scope->>'tenant_id')) WHERE legacy_use_scope IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS event_external_source_uri ON marie_runtime.event_source_registration
    (organization_id, md5(source)) WHERE kind='external';
CREATE INDEX IF NOT EXISTS event_source_workflow_node_idx ON marie_runtime.event_source_registration
    (organization_id, (spec->>'queue'), (spec->>'planner'), (spec->>'node'))
    WHERE enabled AND kind='workflow';

CREATE OR REPLACE FUNCTION marie_runtime.guard_event_source_registration()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='UPDATE' THEN
        IF (OLD.id, OLD.organization_id, OLD.legacy_use_scope, OLD.alias, OLD.kind, OLD.source, OLD.self_service)
            IS DISTINCT FROM
           (NEW.id, NEW.organization_id, NEW.legacy_use_scope, NEW.alias, NEW.kind, NEW.source, NEW.self_service) THEN
            RAISE EXCEPTION 'Source identity is immutable' USING ERRCODE='42501';
        END IF;
        NEW.updated_at := now();
    ELSE
        PERFORM marie_runtime.reserve_event_source(NEW.organization_id, (NEW.legacy_use_scope->>'tenant_id')::uuid, NEW.source, NEW.kind);
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER guard_event_source_registration BEFORE INSERT OR UPDATE ON marie_runtime.event_source_registration
FOR EACH ROW EXECUTE FUNCTION marie_runtime.guard_event_source_registration();
