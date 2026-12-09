-- Addressed sensor events do not participate in either event bus scope.
CREATE OR REPLACE FUNCTION {schema}.valid_event_owner(scope text, org uuid)
RETURNS boolean LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE scope
        WHEN 'ORGANIZATION' THEN org IS NOT NULL AND org <> '00000000-0000-0000-0000-000000000000'
        WHEN 'PLATFORM' THEN org IS NULL
        ELSE false END
$$;

ALTER TABLE {schema}.event_log
    ADD COLUMN IF NOT EXISTS bus text,
    ADD COLUMN IF NOT EXISTS organization_id uuid,
    ADD COLUMN IF NOT EXISTS scope text;

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint
        WHERE conrelid = '{schema}.event_log'::regclass AND conname = 'event_log_bus_scope') THEN
        ALTER TABLE {schema}.event_log ADD CONSTRAINT event_log_bus_scope CHECK (
            (bus IS NULL AND scope IS NULL AND organization_id IS NULL)
            OR (bus IS NOT NULL AND bus = 'default' AND sensor_external_id IS NULL
                AND {schema}.valid_event_owner(scope, organization_id))
        );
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
    organization_id uuid,
    scope text NOT NULL DEFAULT 'ORGANIZATION' CHECK ({schema}.valid_event_owner(scope,organization_id)),
    source text COLLATE "C" NOT NULL CHECK (octet_length(source) BETWEEN 1 AND 2048),
    ce_id text COLLATE "C" NOT NULL CHECK (octet_length(ce_id) BETWEEN 1 AND 512),
    event_id uuid PRIMARY KEY,
    event_log_id bigint NOT NULL UNIQUE,
    UNIQUE NULLS NOT DISTINCT (organization_id, source, ce_id)
);

CREATE INDEX IF NOT EXISTS event_bus_receipt_org_position
    ON {schema}.event_bus_receipt(organization_id, event_log_id DESC);

CREATE TABLE IF NOT EXISTS {schema}.event_bus_pending (
    event_log_id bigint PRIMARY KEY REFERENCES {schema}.event_log(event_log_id) ON DELETE RESTRICT,
    match_shard smallint NOT NULL
);

CREATE TABLE IF NOT EXISTS {schema}.event_log_archive (
    event_log_id bigint PRIMARY KEY,
    event_id uuid NOT NULL UNIQUE REFERENCES {schema}.event_bus_receipt(event_id),
    bus text NOT NULL,
    organization_id uuid,
    scope text NOT NULL DEFAULT 'ORGANIZATION' CHECK ({schema}.valid_event_owner(scope,organization_id)),
    received_at timestamptz NOT NULL,
    source text NOT NULL,
    payload jsonb NOT NULL
);
-- Archive the payload before permitting deletion from the active log.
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
    ON {schema}.event_log_archive(organization_id, received_at, event_log_id);

CREATE OR REPLACE VIEW {schema}.event_bus_readable AS
    SELECT bus, organization_id, event_id, event_log_id, received_at, source, payload, false AS archived, scope
    FROM {schema}.event_log WHERE bus IS NOT NULL
    UNION ALL
    SELECT bus, organization_id, event_id, event_log_id, received_at, source, payload, true AS archived, scope
    FROM {schema}.event_log_archive;

CREATE OR REPLACE FUNCTION {schema}.event_bus_lookup(p_org uuid, p_event uuid)
RETURNS SETOF {schema}.event_bus_readable LANGUAGE sql STABLE AS $$
    SELECT e.* FROM {schema}.event_bus_receipt r
    JOIN {schema}.event_bus_readable e USING (bus, organization_id, event_log_id, event_id)
    WHERE r.bus = 'default' AND r.organization_id = p_org AND r.event_id = p_event
$$;

CREATE OR REPLACE FUNCTION marie_runtime.scheduler_event_source(uri text)
RETURNS boolean LANGUAGE sql IMMUTABLE STRICT AS $$
    SELECT lower(uri) LIKE ANY(ARRAY['urn:marie:review:%','urn:marie:suspension:%','urn:marie:timer:%'])
        OR lower(uri) ~ '^urn:marie:job:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
$$;

-- Preserve exact source ownership and producer kind after a registration is removed.
CREATE TABLE IF NOT EXISTS {schema}.event_bus_source (
    source text COLLATE "C" NOT NULL CHECK (octet_length(source) BETWEEN 1 AND 2048),
    organization_id uuid NOT NULL,
    producer_kind text NOT NULL DEFAULT 'unclassified'
        CHECK (producer_kind IN ('unclassified','external','workflow','webhook')),
    PRIMARY KEY (source),
    CHECK (NOT marie_runtime.scheduler_event_source(source) OR
        (producer_kind='unclassified' AND source=ANY(ARRAY[
            'urn:marie:job:' || organization_id::text,
            'urn:marie:review:' || organization_id::text,
            'urn:marie:suspension:' || organization_id::text,
            'urn:marie:timer:' || organization_id::text
        ]))),
    CHECK (NOT starts_with(lower(source),'urn:marie:organization:') OR
        (starts_with(source,'urn:marie:organization:' || organization_id::text || ':') AND
         length(source) > length('urn:marie:organization:' || organization_id::text || ':')))
);

CREATE TABLE IF NOT EXISTS {schema}.event_bus_quota (
    organization_id uuid PRIMARY KEY REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    rate_per_second integer NOT NULL DEFAULT 100 CHECK (rate_per_second > 0),
    burst_size integer NOT NULL DEFAULT 500 CHECK (burst_size > 0),
    tokens numeric NOT NULL DEFAULT 500 CHECK (tokens >= 0),
    refilled_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE OR REPLACE FUNCTION {schema}.event_bus_publish(p_org uuid, envelope jsonb)
RETURNS TABLE(status text, event_id uuid, event_log_id bigint) LANGUAGE plpgsql AS $$
DECLARE
    accepted jsonb;
    available numeric;
    charged_at timestamptz;
    original jsonb;
    receipt {schema}.event_bus_receipt%ROWTYPE;
BEGIN
    IF jsonb_typeof(envelope) IS DISTINCT FROM 'object'
       OR envelope->'specversion' IS DISTINCT FROM '"1.0"'::jsonb
       OR EXISTS (SELECT FROM unnest(ARRAY['source','id','type']) k
                  WHERE jsonb_typeof(envelope->k) IS DISTINCT FROM 'string' OR envelope->>k = '')
       OR (envelope ? 'data' AND jsonb_typeof(envelope->'data') <> 'object')
       OR envelope ? 'data_base64' THEN
        RAISE EXCEPTION 'Invalid structured CloudEvent' USING ERRCODE = '22023';
    END IF;
    IF octet_length(envelope->>'source') > 2048 OR octet_length(envelope->>'id') > 512 THEN
        RAISE EXCEPTION 'CloudEvent source exceeds 2048 bytes or id exceeds 512 bytes' USING ERRCODE='22023';
    END IF;
    -- Null context attributes decode to absent. Nested nulls in data are significant.
    SELECT jsonb_object_agg(key, value) INTO accepted
        FROM jsonb_each(envelope) WHERE value <> 'null'::jsonb;
    PERFORM {schema}.event_bus_lock_entries(p_org, jsonb_build_array(accepted));
    SELECT r.* INTO receipt FROM {schema}.event_bus_receipt r
        WHERE r.organization_id=p_org AND r.source=accepted->>'source' AND r.ce_id=accepted->>'id';
    IF FOUND THEN
        SELECT e.payload INTO STRICT original FROM {schema}.event_bus_lookup(p_org,receipt.event_id) e;
        RETURN QUERY SELECT CASE WHEN ('{"datacontenttype":"application/json"}'::jsonb || original)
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
    INSERT INTO {schema}.event_log AS l (scope, bus, organization_id, source, payload, received_at)
        VALUES ('ORGANIZATION','default',p_org,accepted->>'source',accepted,charged_at)
        RETURNING l.event_id,l.event_log_id INTO receipt.event_id,receipt.event_log_id;
    INSERT INTO {schema}.event_bus_receipt(bus,organization_id,source,ce_id,event_id,event_log_id)
        VALUES ('default',p_org,accepted->>'source',accepted->>'id',receipt.event_id,receipt.event_log_id);
    INSERT INTO {schema}.event_bus_pending(event_log_id) VALUES (receipt.event_log_id);
    PERFORM pg_notify('event_bus','{}');
    RETURN QUERY SELECT 'accepted'::text, receipt.event_id, receipt.event_log_id;
END $$;

CREATE OR REPLACE FUNCTION {schema}.cleanup_old_events(retention_days integer DEFAULT 14)
RETURNS integer LANGUAGE plpgsql AS $$
DECLARE
    deleted_count integer;
BEGIN
    DELETE FROM {schema}.event_log WHERE bus IS NULL AND received_at < now()-make_interval(days => retention_days);
    GET DIAGNOSTICS deleted_count = ROW_COUNT;
    RETURN deleted_count;
END $$;
