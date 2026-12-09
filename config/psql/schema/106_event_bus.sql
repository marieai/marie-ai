-- Existing rows and addressed writers remain outside the shared event bus.
ALTER TABLE {schema}.event_log
    ADD COLUMN IF NOT EXISTS bus text,
    ADD COLUMN IF NOT EXISTS organization_id uuid,
    ADD COLUMN IF NOT EXISTS tenant_id uuid,
    ADD COLUMN IF NOT EXISTS workspace_id uuid;

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint
        WHERE conrelid = '{schema}.event_log'::regclass AND conname = 'event_log_bus_scope') THEN
        ALTER TABLE {schema}.event_log ADD CONSTRAINT event_log_bus_scope CHECK (
            (bus IS NULL AND organization_id IS NULL AND tenant_id IS NULL AND workspace_id IS NULL)
            OR (bus IS NOT NULL AND bus = 'default' AND organization_id IS NOT NULL
                AND tenant_id IS NOT NULL AND sensor_external_id IS NULL)
        ) NOT VALID;
    END IF;
END $$;

-- CloudEvents source URIs can exceed a B-tree entry. All existing source
-- lookups use equality. A large installation can prebuild the hash index
-- concurrently under the name below before applying this migration.
DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_class c JOIN pg_am a ON a.oid=c.relam
               WHERE c.oid=to_regclass('{schema}.idx_event_log_source') AND a.amname='btree') THEN
        CREATE INDEX IF NOT EXISTS idx_event_log_source_hash ON {schema}.event_log USING hash(source);
        DROP INDEX {schema}.idx_event_log_source;
        ALTER INDEX {schema}.idx_event_log_source_hash RENAME TO idx_event_log_source;
    END IF;
END $$;

-- BIGSERIAL ordinarily allocates before a BEFORE INSERT trigger. Allocate inside
-- the trigger so all addressed writers, including previous gateway versions and
-- Studio, commit a given sensor's events in cursor order.
ALTER TABLE {schema}.event_log ALTER COLUMN event_log_id DROP DEFAULT;
CREATE OR REPLACE FUNCTION {schema}.event_log_allocate_position() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.sensor_external_id IS NOT NULL THEN
        PERFORM pg_advisory_xact_lock(hashtextextended('event-sensor:' || NEW.sensor_external_id::text, 0));
    END IF;
    NEW.event_log_id := nextval(pg_get_serial_sequence('{schema}.event_log', 'event_log_id'));
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS event_log_allocate_position ON {schema}.event_log;
CREATE TRIGGER event_log_allocate_position BEFORE INSERT ON {schema}.event_log
    FOR EACH ROW WHEN (NEW.event_log_id IS NULL)
    EXECUTE FUNCTION {schema}.event_log_allocate_position();

DROP TRIGGER IF EXISTS trg_event_log_notify ON {schema}.event_log;
CREATE TRIGGER trg_event_log_notify AFTER INSERT ON {schema}.event_log
    FOR EACH ROW WHEN (NEW.bus IS NULL)
    EXECUTE FUNCTION {schema}.notify_sensor_event();

CREATE TABLE IF NOT EXISTS {schema}.event_bus_receipt (
    bus text NOT NULL CHECK (bus = 'default'),
    organization_id uuid NOT NULL,
    tenant_id uuid NOT NULL,
    workspace_id uuid,
    source text COLLATE "C" NOT NULL,
    ce_id text COLLATE "C" NOT NULL,
    identity_digest bytea NOT NULL,
    event_id uuid PRIMARY KEY,
    event_log_id bigint NOT NULL UNIQUE,
    UNIQUE (bus, organization_id, tenant_id, identity_digest),
    CHECK (identity_digest = sha256(convert_to(source,'UTF8') || decode('00','hex') || convert_to(ce_id,'UTF8')))
);
CREATE INDEX IF NOT EXISTS event_bus_receipt_org_position
    ON {schema}.event_bus_receipt(organization_id, event_log_id DESC);

CREATE TABLE IF NOT EXISTS {schema}.event_bus_pending (
    event_log_id bigint PRIMARY KEY REFERENCES {schema}.event_log(event_log_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS {schema}.event_log_archive (
    event_log_id bigint PRIMARY KEY,
    event_id uuid NOT NULL UNIQUE REFERENCES {schema}.event_bus_receipt(event_id),
    bus text NOT NULL,
    organization_id uuid NOT NULL,
    tenant_id uuid NOT NULL,
    workspace_id uuid,
    received_at timestamptz NOT NULL,
    source text NOT NULL,
    payload jsonb NOT NULL
);
-- Older installers briefly restore the age-only legacy cleanup function.
-- Even during a rolling upgrade, a canonical event can leave the active log
-- only once its archive record exists in the same transaction.
CREATE OR REPLACE FUNCTION {schema}.event_bus_protect_active() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT FROM {schema}.event_log_archive a WHERE a.event_log_id=OLD.event_log_id AND a.event_id=OLD.event_id) THEN
        RETURN OLD;
    END IF;
    RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS event_bus_protect_active ON {schema}.event_log;
CREATE TRIGGER event_bus_protect_active BEFORE DELETE ON {schema}.event_log
    FOR EACH ROW WHEN (OLD.bus IS NOT NULL) EXECUTE FUNCTION {schema}.event_bus_protect_active();

CREATE INDEX IF NOT EXISTS event_bus_hot_retention
    ON {schema}.event_log(received_at, event_log_id) WHERE bus IS NOT NULL;
CREATE INDEX IF NOT EXISTS event_bus_archive_scope_time
    ON {schema}.event_log_archive(organization_id, tenant_id, received_at, event_log_id);

CREATE OR REPLACE VIEW {schema}.event_bus_readable AS
    SELECT bus, organization_id, tenant_id, event_id, event_log_id, received_at, source, payload, false AS archived, workspace_id
    FROM {schema}.event_log WHERE bus IS NOT NULL
    UNION ALL
    SELECT bus, organization_id, tenant_id, event_id, event_log_id, received_at, source, payload, true AS archived, workspace_id
    FROM {schema}.event_log_archive;

CREATE OR REPLACE FUNCTION {schema}.event_bus_lookup(p_org uuid, p_tenant uuid, p_event uuid)
RETURNS SETOF {schema}.event_bus_readable LANGUAGE sql STABLE AS $$
    SELECT e.* FROM {schema}.event_bus_receipt r
    JOIN {schema}.event_bus_readable e USING (bus, organization_id, event_log_id, event_id)
    WHERE r.bus = 'default' AND r.organization_id = p_org AND r.tenant_id IS NOT DISTINCT FROM p_tenant AND r.event_id = p_event
$$;

-- The first authorized owner binds an exact source. Operators may also insert
-- bindings in advance. Preserve this identity even if its tenant is removed.
CREATE TABLE IF NOT EXISTS {schema}.event_bus_source (
    source_digest bytea PRIMARY KEY,
    source text COLLATE "C" NOT NULL,
    organization_id uuid NOT NULL,
    tenant_id uuid NOT NULL,
    CHECK (source_digest = sha256(convert_to(source,'UTF8')))
);

CREATE TABLE IF NOT EXISTS {schema}.event_bus_quota (
    organization_id uuid PRIMARY KEY REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    rate_per_second integer NOT NULL DEFAULT 100 CHECK (rate_per_second > 0),
    burst_size integer NOT NULL DEFAULT 500 CHECK (burst_size > 0),
    tokens numeric NOT NULL DEFAULT 500 CHECK (tokens >= 0),
    refilled_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

-- The shared quota row serializes publishing transactions within one organization.
-- Acquire it before allocating positions or checking any identities in a batch.
-- Other organizations proceed independently.
DO $install_lock_entries$
BEGIN
    IF to_regprocedure('{schema}.event_bus_lock_sources(uuid,uuid,text[],boolean)') IS NULL THEN
CREATE OR REPLACE FUNCTION {schema}.event_bus_lock_entries(p_org uuid, p_tenant uuid, entries jsonb)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF jsonb_typeof(entries) IS DISTINCT FROM 'array' OR jsonb_array_length(entries) NOT BETWEEN 1 AND 100 THEN
        RAISE EXCEPTION 'Expected a batch of 1 to 100 events' USING ERRCODE = '22023';
    END IF;
    IF p_org IS NULL OR p_tenant IS NULL OR p_org = '00000000-0000-0000-0000-000000000000'
        OR p_tenant = '00000000-0000-0000-0000-000000000000' THEN
        RAISE EXCEPTION 'An active organization and tenant binding is required' USING ERRCODE = '42501';
    END IF;
    PERFORM pg_advisory_xact_lock_shared(hashtextextended('event-rule:' || p_org::text, 0));
    PERFORM 1 FROM marie_runtime.tenant
        WHERE id = p_tenant AND organization_id = p_org AND status = 'active' FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'An active organization and tenant binding is required' USING ERRCODE = '42501';
    END IF;
    INSERT INTO {schema}.event_bus_quota(organization_id) VALUES (p_org) ON CONFLICT DO NOTHING;
    PERFORM 1 FROM {schema}.event_bus_quota WHERE organization_id=p_org FOR UPDATE;
    IF EXISTS (SELECT FROM jsonb_array_elements(entries) e
               WHERE jsonb_typeof(e->'source') IS DISTINCT FROM 'string' OR e->>'source'='') THEN
        RAISE EXCEPTION 'A CloudEvent source is required' USING ERRCODE = '22023';
    END IF;
    -- Different organizations can reserve overlapping unclaimed source sets. Use
    -- the unique index order everywhere so reversed batches cannot deadlock.
    INSERT INTO {schema}.event_bus_source(source_digest,source,organization_id,tenant_id)
        SELECT DISTINCT sha256(convert_to(e->>'source','UTF8')), (e->>'source') COLLATE "C", p_org, p_tenant
        FROM jsonb_array_elements(entries) e ORDER BY 1
        ON CONFLICT (source_digest) DO NOTHING;
    IF EXISTS (
        SELECT FROM jsonb_array_elements(entries) e
        JOIN {schema}.event_bus_source s ON s.source_digest=sha256(convert_to(e->>'source','UTF8'))
        WHERE s.source <> ((e->>'source') COLLATE "C") OR s.organization_id<>p_org OR s.tenant_id<>p_tenant
    ) THEN
        RAISE EXCEPTION 'CloudEvent source is bound to another owner' USING ERRCODE = '42501';
    END IF;
END $$;
    END IF;
END $install_lock_entries$;

CREATE OR REPLACE FUNCTION {schema}.event_bus_publish(p_org uuid, p_tenant uuid, envelope jsonb, p_workspace_id uuid DEFAULT NULL)
RETURNS TABLE(status text, event_id uuid, event_log_id bigint) LANGUAGE plpgsql AS $$
DECLARE
    accepted jsonb;
    available numeric;
    charged_at timestamptz;
    original jsonb;
    digest bytea;
    receipt {schema}.event_bus_receipt%ROWTYPE;
BEGIN
    IF p_workspace_id = '00000000-0000-0000-0000-000000000000' THEN
        RAISE EXCEPTION 'Workspace binding must be non-nil' USING ERRCODE = '42501';
    END IF;
    IF jsonb_typeof(envelope) IS DISTINCT FROM 'object'
       OR envelope->'specversion' IS DISTINCT FROM '"1.0"'::jsonb
       OR EXISTS (SELECT FROM unnest(ARRAY['source','id','type']) k
                  WHERE jsonb_typeof(envelope->k) IS DISTINCT FROM 'string' OR envelope->>k = '')
       OR (envelope ? 'data' AND jsonb_typeof(envelope->'data') <> 'object')
       OR envelope ? 'data_base64' THEN
        RAISE EXCEPTION 'Invalid structured CloudEvent' USING ERRCODE = '22023';
    END IF;
    -- Null context attributes decode to absent. Nested nulls in data are significant.
    SELECT jsonb_object_agg(key, value) INTO accepted
        FROM jsonb_each(envelope) WHERE value <> 'null'::jsonb;
    PERFORM {schema}.event_bus_lock_entries(p_org, p_tenant, jsonb_build_array(accepted));
    digest := sha256(convert_to(accepted->>'source','UTF8') || decode('00','hex') || convert_to(accepted->>'id','UTF8'));
    SELECT r.* INTO receipt FROM {schema}.event_bus_receipt r
        WHERE r.bus='default' AND r.organization_id=p_org AND r.tenant_id IS NOT DISTINCT FROM p_tenant AND r.identity_digest=digest;
    IF FOUND THEN
        IF receipt.source <> ((accepted->>'source') COLLATE "C") OR receipt.ce_id <> ((accepted->>'id') COLLATE "C") THEN
            RAISE EXCEPTION 'Event identity digest collision' USING ERRCODE = 'XX000';
        END IF;
        SELECT e.payload INTO STRICT original FROM {schema}.event_bus_lookup(p_org,p_tenant,receipt.event_id) e;
        RETURN QUERY SELECT CASE WHEN receipt.workspace_id IS NOT DISTINCT FROM p_workspace_id
            AND ('{"datacontenttype":"application/json"}'::jsonb || original)
              = ('{"datacontenttype":"application/json"}'::jsonb || accepted) THEN 'duplicate' ELSE 'conflict' END,
            receipt.event_id, receipt.event_log_id;
        RETURN;
    END IF;
    charged_at := clock_timestamp();
    SELECT least(q.burst_size, q.tokens + q.rate_per_second *
                 greatest(0, extract(epoch FROM charged_at - q.refilled_at)))
        INTO STRICT available FROM {schema}.event_bus_quota q WHERE q.organization_id=p_org;
    IF available < 1 THEN
        RAISE EXCEPTION 'Organization event publish rate exceeded' USING ERRCODE = 'P0429';
    END IF;
    UPDATE {schema}.event_bus_quota q SET tokens=available-1, refilled_at=greatest(charged_at,q.refilled_at)
        WHERE q.organization_id=p_org;
    INSERT INTO {schema}.event_log AS l (bus, organization_id, tenant_id, workspace_id, source, payload, received_at)
        VALUES ('default',p_org,p_tenant,p_workspace_id,accepted->>'source',accepted,charged_at)
        RETURNING l.event_id,l.event_log_id INTO receipt.event_id,receipt.event_log_id;
    INSERT INTO {schema}.event_bus_receipt(bus,organization_id,tenant_id,workspace_id,source,ce_id,identity_digest,event_id,event_log_id)
        VALUES ('default',p_org,p_tenant,p_workspace_id,accepted->>'source',accepted->>'id',digest,receipt.event_id,receipt.event_log_id);
    INSERT INTO {schema}.event_bus_pending(event_log_id) VALUES (receipt.event_log_id);
    PERFORM pg_notify('event_bus','{}');
    RETURN QUERY SELECT 'accepted'::text, receipt.event_id, receipt.event_log_id;
END $$;

-- 107 replaces this predicate once delivery state is installed. Preserve its
-- implementation when the scheduler reapplies the numbered schema files.
DO $$
BEGIN
    IF to_regprocedure('{schema}.event_bus_delivery_complete(uuid)') IS NULL THEN
        CREATE FUNCTION {schema}.event_bus_delivery_complete(uuid)
        RETURNS boolean LANGUAGE sql STABLE AS 'SELECT false';
    END IF;
END $$;

-- Reapplying the bundle must preserve the later scope-aware archive writer.
DO $install_archive$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_attribute WHERE attrelid='{schema}.event_log_archive'::regclass
                   AND attname='scope' AND NOT attisdropped) THEN
CREATE OR REPLACE FUNCTION {schema}.event_bus_archive(
    cutoff timestamptz DEFAULT now()-interval '7 days', batch_size integer DEFAULT 200
) RETURNS integer LANGUAGE plpgsql AS $$
DECLARE
    selected bigint[];
    moved integer;
BEGIN
    IF cutoff IS NULL OR batch_size IS NULL OR batch_size NOT BETWEEN 1 AND 10000 THEN
        RAISE EXCEPTION 'Archive requires a cutoff and batch size between 1 and 10000' USING ERRCODE = '22023';
    END IF;
    SELECT array_agg(candidate.event_log_id) INTO selected FROM (
        SELECT l.event_log_id FROM {schema}.event_log l
        JOIN {schema}.event_bus_receipt r USING(event_log_id,event_id)
        WHERE l.bus='default' AND l.received_at < cutoff
          AND NOT EXISTS (SELECT FROM {schema}.event_bus_pending p WHERE p.event_log_id=l.event_log_id)
          AND {schema}.event_bus_delivery_complete(l.event_id)
        ORDER BY l.received_at,l.event_log_id LIMIT batch_size FOR UPDATE OF r,l SKIP LOCKED
    ) candidate;
    -- Recheck after acquiring the locks, using a fresh READ COMMITTED snapshot.
    WITH archived AS (
        INSERT INTO {schema}.event_log_archive(event_log_id,event_id,bus,organization_id,tenant_id,workspace_id,received_at,source,payload)
            SELECT l.event_log_id,l.event_id,l.bus,l.organization_id,l.tenant_id,l.workspace_id,l.received_at,l.source,l.payload
            FROM {schema}.event_log l WHERE l.event_log_id=ANY(selected)
              AND l.bus='default' AND l.received_at < cutoff
              AND NOT EXISTS (SELECT FROM {schema}.event_bus_pending p WHERE p.event_log_id=l.event_log_id)
              AND {schema}.event_bus_delivery_complete(l.event_id)
            RETURNING event_log_id
    ) SELECT array_agg(event_log_id) INTO selected FROM archived;
    DELETE FROM {schema}.event_log l WHERE l.event_log_id=ANY(selected);
    GET DIAGNOSTICS moved = ROW_COUNT;
    RETURN moved;
END $$;
    END IF;
END $install_archive$;

CREATE OR REPLACE FUNCTION {schema}.cleanup_old_events(retention_days integer DEFAULT 14)
RETURNS integer LANGUAGE plpgsql AS $$
DECLARE
    deleted_count integer;
BEGIN
    DELETE FROM {schema}.event_log WHERE bus IS NULL AND received_at < now()-make_interval(days => retention_days);
    GET DIAGNOSTICS deleted_count = ROW_COUNT;
    RETURN deleted_count;
END $$;
