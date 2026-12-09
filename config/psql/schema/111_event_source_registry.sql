-- Keep source identity after a registration is disabled. In particular, an old
-- HTTP grant or archived occurrence must never become an authorized native fact.
CREATE OR REPLACE FUNCTION marie_runtime.reserve_event_source(p_org uuid, p_source text, p_kind text)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF p_source IS NULL OR p_source = '' OR marie_runtime.scheduler_event_source(p_source)
       OR (lower(p_source) LIKE 'urn:marie:webhook:%' AND p_kind <> 'webhook')
       OR p_kind IS NULL OR p_kind NOT IN ('external','workflow','webhook') THEN
        RAISE EXCEPTION 'Reserved or invalid event source' USING ERRCODE='42501';
    END IF;
    INSERT INTO {schema}.event_bus_source(source_digest,source,organization_id,producer_kind)
        VALUES (sha256(convert_to(p_source,'UTF8')),p_source,p_org,p_kind)
        ON CONFLICT (source_digest) DO NOTHING;
    IF NOT EXISTS (SELECT FROM {schema}.event_bus_source
                    WHERE source_digest=sha256(convert_to(p_source,'UTF8')) AND source=p_source
                      AND organization_id=p_org AND producer_kind=p_kind) THEN
        RAISE EXCEPTION 'Event source is already reserved' USING ERRCODE='42501';
    END IF;
END $$;

-- Native appends and HTTP requests acquire the same organization and per-source
-- locks. Only an authorized HTTP request can mark a previously unused URI external.
CREATE OR REPLACE FUNCTION {schema}.event_bus_lock_sources(p_org uuid, sources text[], external_publish boolean)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF sources IS NULL OR cardinality(sources) NOT BETWEEN 1 AND 100 OR
       EXISTS (SELECT FROM unnest(sources) uri WHERE uri IS NULL OR uri='') THEN
        RAISE EXCEPTION 'Expected a batch of 1 to 100 event sources' USING ERRCODE = '22023';
    END IF;
    IF p_org IS NULL OR p_org = '00000000-0000-0000-0000-000000000000' THEN
        RAISE EXCEPTION 'An organization is required' USING ERRCODE = '42501';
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
    INSERT INTO {schema}.event_bus_quota(organization_id) VALUES (p_org) ON CONFLICT DO NOTHING;
    PERFORM 1 FROM {schema}.event_bus_quota WHERE organization_id=p_org FOR UPDATE;
    INSERT INTO {schema}.event_bus_source(source_digest,source,organization_id,producer_kind)
        SELECT DISTINCT sha256(convert_to(uri,'UTF8')), uri COLLATE "C", p_org,
               CASE WHEN external_publish THEN 'external' ELSE 'unclassified' END
          FROM unnest(sources) uri ORDER BY 1 ON CONFLICT (source_digest) DO NOTHING;
    IF EXISTS (
        SELECT FROM unnest(sources) uri JOIN {schema}.event_bus_source s ON s.source_digest=sha256(convert_to(uri,'UTF8'))
        WHERE s.source<>(uri COLLATE "C") OR s.organization_id<>p_org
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

-- Native appends bind ownership without conferring external publishing rights.
CREATE OR REPLACE FUNCTION {schema}.event_bus_lock_entries(p_org uuid, entries jsonb)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF jsonb_typeof(entries) IS DISTINCT FROM 'array' OR jsonb_array_length(entries) NOT BETWEEN 1 AND 100 THEN
        RAISE EXCEPTION 'Expected a batch of 1 to 100 events' USING ERRCODE = '22023';
    END IF;
    IF EXISTS (SELECT FROM jsonb_array_elements(entries) e WHERE jsonb_typeof(e->'source') IS DISTINCT FROM 'string') THEN
        RAISE EXCEPTION 'A CloudEvent source is required' USING ERRCODE = '22023';
    END IF;
    PERFORM {schema}.event_bus_lock_sources(p_org,ARRAY(SELECT e->>'source' FROM jsonb_array_elements(entries) e),false);
END $$;

CREATE TABLE IF NOT EXISTS marie_runtime.event_source_registration (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    alias text NOT NULL CHECK (alias ~ '^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$'),
    kind text NOT NULL CHECK (kind IN ('external','workflow','webhook')),
    source text COLLATE "C" NOT NULL CHECK (source <> ''),
    spec jsonb NOT NULL CHECK (jsonb_typeof(spec)='object'),
    signing_ciphertext bytea,
    enabled boolean NOT NULL DEFAULT true,
    self_service boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((signing_ciphertext IS NOT NULL) = (kind = 'webhook')),
    CHECK (self_service OR lower(source) NOT LIKE 'urn:marie:webhook:%'),
    CHECK (NOT self_service OR (kind='webhook' AND source='urn:marie:webhook:' || organization_id::text || ':' || alias))
);
CREATE UNIQUE INDEX IF NOT EXISTS event_source_org_alias ON marie_runtime.event_source_registration(organization_id, alias);
CREATE UNIQUE INDEX IF NOT EXISTS event_external_source_uri ON marie_runtime.event_source_registration
    (organization_id, md5(source)) WHERE kind='external';
CREATE INDEX IF NOT EXISTS event_source_workflow_node_idx ON marie_runtime.event_source_registration
    (organization_id, (spec->>'queue'), (spec->>'planner'), (spec->>'node'))
    WHERE enabled AND kind='workflow';

CREATE OR REPLACE FUNCTION marie_runtime.guard_event_source_registration()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='UPDATE' THEN
        IF (OLD.id, OLD.organization_id, OLD.alias, OLD.kind, OLD.source, OLD.self_service)
            IS DISTINCT FROM
           (NEW.id, NEW.organization_id, NEW.alias, NEW.kind, NEW.source, NEW.self_service) THEN
            RAISE EXCEPTION 'Source identity is immutable' USING ERRCODE='42501';
        END IF;
        NEW.updated_at := now();
    ELSE
        PERFORM marie_runtime.reserve_event_source(NEW.organization_id, NEW.source, NEW.kind);
    END IF;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER guard_event_source_registration BEFORE INSERT OR UPDATE ON marie_runtime.event_source_registration
FOR EACH ROW EXECUTE FUNCTION marie_runtime.guard_event_source_registration();
