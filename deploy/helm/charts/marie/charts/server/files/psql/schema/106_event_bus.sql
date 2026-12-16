-- The scope label applies only to bus records. Sensor events have a null bus.
CREATE OR REPLACE FUNCTION {schema}.event_owner_scope(org uuid)
RETURNS text LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
    SELECT CASE WHEN org IS NULL THEN 'PLATFORM' ELSE 'ORGANIZATION' END
$$;

ALTER TABLE {schema}.event_log
    ADD COLUMN IF NOT EXISTS bus text,
    ADD COLUMN IF NOT EXISTS organization_id uuid CHECK (organization_id <> '00000000-0000-0000-0000-000000000000');

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint
        WHERE conrelid = '{schema}.event_log'::regclass AND conname = 'event_log_bus_scope') THEN
        ALTER TABLE {schema}.event_log ADD CONSTRAINT event_log_bus_scope CHECK (
            CASE WHEN bus IS NULL THEN organization_id IS NULL
                 ELSE bus = 'default' AND sensor_external_id IS NULL END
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
    organization_id uuid CHECK (organization_id <> '00000000-0000-0000-0000-000000000000'),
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
    organization_id uuid CHECK (organization_id <> '00000000-0000-0000-0000-000000000000'),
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
    SELECT bus, organization_id, event_id, event_log_id, received_at, source, payload,
           false AS archived, {schema}.event_owner_scope(organization_id) AS scope
    FROM {schema}.event_log WHERE bus = 'default'
    UNION ALL
    SELECT 'default'::text, organization_id, event_id, event_log_id, received_at, source, payload,
           true AS archived, {schema}.event_owner_scope(organization_id)
    FROM {schema}.event_log_archive;

CREATE OR REPLACE FUNCTION {schema}.event_bus_lookup(p_org uuid, p_event uuid)
RETURNS SETOF {schema}.event_bus_readable LANGUAGE sql STABLE AS $$
    SELECT e.* FROM {schema}.event_bus_receipt r
    JOIN {schema}.event_bus_readable e USING (organization_id, event_log_id, event_id)
    WHERE r.organization_id = p_org AND r.event_id = p_event
$$;

CREATE OR REPLACE FUNCTION marie_runtime.scheduler_event_source(uri text)
RETURNS boolean LANGUAGE sql IMMUTABLE STRICT AS $$
    SELECT lower(uri) LIKE ANY(ARRAY['urn:marie:review:%','urn:marie:suspension:%','urn:marie:timer:%'])
        OR lower(uri) ~ '^urn:marie:job:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
$$;

-- Preserve the producer kind within its organization after a registration is removed.
CREATE TABLE IF NOT EXISTS {schema}.event_bus_source (
    source text COLLATE "C" NOT NULL CHECK (octet_length(source) BETWEEN 1 AND 2048),
    organization_id uuid NOT NULL,
    producer_kind text NOT NULL DEFAULT 'unclassified'
        CHECK (producer_kind IN ('unclassified','external','workflow','webhook')),
    PRIMARY KEY (organization_id, source),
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

CREATE OR REPLACE FUNCTION {schema}.event_bus_envelope(envelope jsonb)
RETURNS jsonb LANGUAGE plpgsql IMMUTABLE AS $$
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
    RETURN (SELECT jsonb_object_agg(key,value) FROM jsonb_each(envelope) WHERE value <> 'null'::jsonb);
END $$;

-- Call only after the producer has proved ownership and serialized its occurrence.
-- DAG lifecycle facts compare their complete stored envelope, without media-type defaults.
CREATE OR REPLACE FUNCTION {schema}.event_bus_append(
    p_org uuid, accepted jsonb, defaults jsonb DEFAULT '{"datacontenttype":"application/json"}'::jsonb
) RETURNS TABLE(status text, event_id uuid, event_log_id bigint) LANGUAGE plpgsql AS $$
DECLARE
    receipt {schema}.event_bus_receipt%ROWTYPE;
    original jsonb;
BEGIN
    SELECT r.* INTO receipt FROM {schema}.event_bus_receipt r
        WHERE (r.organization_id=p_org OR (p_org IS NULL AND r.organization_id IS NULL))
          AND r.source=accepted->>'source' AND r.ce_id=accepted->>'id';
    IF FOUND THEN
        SELECT e.payload INTO STRICT original FROM {schema}.event_bus_readable e
            WHERE e.event_log_id=receipt.event_log_id AND e.event_id=receipt.event_id;
        RETURN QUERY SELECT CASE WHEN (defaults || original) = (defaults || accepted)
            THEN 'duplicate' ELSE 'conflict' END, receipt.event_id, receipt.event_log_id;
        RETURN;
    END IF;
    INSERT INTO {schema}.event_log AS l (bus,organization_id,source,payload,received_at)
        VALUES ('default',p_org,accepted->>'source',accepted,
                CASE WHEN p_org IS NULL THEN now() ELSE clock_timestamp() END)
        RETURNING l.event_id,l.event_log_id INTO receipt.event_id,receipt.event_log_id;
    INSERT INTO {schema}.event_bus_receipt(organization_id,source,ce_id,event_id,event_log_id)
        VALUES (p_org,accepted->>'source',accepted->>'id',receipt.event_id,receipt.event_log_id);
    INSERT INTO {schema}.event_bus_pending(event_log_id) VALUES (receipt.event_log_id);
    PERFORM pg_notify('event_bus','{}');
    RETURN QUERY SELECT 'accepted'::text, receipt.event_id, receipt.event_log_id;
END $$;
REVOKE ALL ON FUNCTION {schema}.event_bus_append(uuid,jsonb,jsonb) FROM PUBLIC;

-- Both metered entry points hold the organization's quota row lock through append.
CREATE OR REPLACE FUNCTION {schema}.event_bus_append_metered(p_org uuid, entries jsonb[])
RETURNS TABLE(status text, event_id uuid, event_log_id bigint) LANGUAGE plpgsql AS $$
DECLARE
    new_events integer;
    available numeric;
    charged_at timestamptz := clock_timestamp();
    envelope jsonb;
BEGIN
    SELECT count(*) INTO new_events FROM (
        SELECT DISTINCT (e->>'source') COLLATE "C" AS source, (e->>'id') COLLATE "C" AS ce_id
        FROM unnest(entries) e
    ) k WHERE NOT EXISTS (SELECT FROM {schema}.event_bus_receipt r
        WHERE r.organization_id=p_org AND r.source=k.source AND r.ce_id=k.ce_id);
    IF new_events > 0 THEN
        SELECT least(q.burst_size, q.tokens + q.rate_per_second *
                     greatest(0, extract(epoch FROM charged_at - q.refilled_at)))
            INTO STRICT available FROM {schema}.event_bus_quota q WHERE q.organization_id=p_org;
        IF available < new_events THEN
            RAISE EXCEPTION 'Organization event publish rate exceeded' USING ERRCODE = 'P0429';
        END IF;
        UPDATE {schema}.event_bus_quota q SET tokens=available-new_events, refilled_at=greatest(charged_at,q.refilled_at)
            WHERE q.organization_id=p_org;
    END IF;
    FOREACH envelope IN ARRAY entries LOOP
        RETURN QUERY SELECT * FROM {schema}.event_bus_append(p_org,envelope);
    END LOOP;
END $$;
REVOKE ALL ON FUNCTION {schema}.event_bus_append_metered(uuid,jsonb[]) FROM PUBLIC;

-- Native organization producers have already established their identity (e.g. a signed webhook).
CREATE OR REPLACE FUNCTION {schema}.event_bus_publish(p_org uuid, envelope jsonb)
RETURNS TABLE(status text, event_id uuid, event_log_id bigint)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    accepted jsonb := {schema}.event_bus_envelope(envelope);
BEGIN
    PERFORM {schema}.event_bus_lock_sources(p_org,ARRAY[accepted->>'source'],false);
    RETURN QUERY SELECT * FROM {schema}.event_bus_append_metered(p_org,ARRAY[accepted]);
END $$;
REVOKE ALL ON FUNCTION {schema}.event_bus_publish(uuid,jsonb) FROM PUBLIC;

-- The gateway passes only validated members after checking the credential's complete source set.
CREATE OR REPLACE FUNCTION {schema}.event_bus_publish_external_batch(p_org uuid, entries jsonb)
RETURNS TABLE(status text, event_id uuid, event_log_id bigint)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    accepted jsonb[];
BEGIN
    IF jsonb_typeof(entries) IS DISTINCT FROM 'array' OR jsonb_array_length(entries) NOT BETWEEN 1 AND 100 THEN
        RAISE EXCEPTION 'Expected a batch of 1 to 100 events' USING ERRCODE='22023';
    END IF;
    accepted := ARRAY(SELECT {schema}.event_bus_envelope(e) FROM jsonb_array_elements(entries) e);
    PERFORM {schema}.event_bus_lock_sources(p_org,ARRAY(SELECT e->>'source' FROM unnest(accepted) e),true);
    RETURN QUERY SELECT * FROM {schema}.event_bus_append_metered(p_org,accepted);
END $$;
REVOKE ALL ON FUNCTION {schema}.event_bus_publish_external_batch(uuid,jsonb) FROM PUBLIC;

CREATE OR REPLACE FUNCTION {schema}.cleanup_old_events(retention_days integer DEFAULT 14)
RETURNS integer LANGUAGE plpgsql AS $$
DECLARE
    deleted_count integer;
BEGIN
    DELETE FROM {schema}.event_log WHERE bus IS NULL AND received_at < now()-make_interval(days => retention_days);
    GET DIAGNOSTICS deleted_count = ROW_COUNT;
    RETURN deleted_count;
END $$;

COMMENT ON FUNCTION {schema}.cleanup_old_events(INTEGER) IS
    'Deletes non-bus event log entries older than the retention period.';
