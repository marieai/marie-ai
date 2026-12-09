CREATE UNIQUE INDEX IF NOT EXISTS event_platform_receipt_identity ON {schema}.event_bus_receipt(identity_digest)
    WHERE scope='PLATFORM';
CREATE UNIQUE INDEX IF NOT EXISTS event_platform_rule_name ON {schema}.event_rule(name) WHERE scope='PLATFORM';

CREATE INDEX IF NOT EXISTS event_platform_log_time ON {schema}.event_log(received_at DESC,event_log_id DESC)
    WHERE scope='PLATFORM';
CREATE INDEX IF NOT EXISTS event_organization_log_time ON {schema}.event_log(organization_id,received_at DESC,event_log_id DESC)
    WHERE scope='ORGANIZATION';
CREATE INDEX IF NOT EXISTS event_platform_archive_time ON {schema}.event_log_archive(received_at DESC,event_log_id DESC)
    WHERE scope='PLATFORM';

-- Only trusted deployment publishers may call this entry point.
CREATE OR REPLACE FUNCTION {schema}.event_bus_publish_platform(envelope jsonb)
RETURNS TABLE(status text,event_id uuid,event_log_id bigint) LANGUAGE plpgsql AS $$
DECLARE
    accepted jsonb;
    original jsonb;
    digest bytea;
    receipt {schema}.event_bus_receipt%ROWTYPE;
BEGIN
    IF jsonb_typeof(envelope) IS DISTINCT FROM 'object'
       OR envelope->'specversion' IS DISTINCT FROM '"1.0"'::jsonb
       OR EXISTS (SELECT FROM unnest(ARRAY['source','id','type']) k
                  WHERE jsonb_typeof(envelope->k) IS DISTINCT FROM 'string' OR envelope->>k='')
       OR (envelope ? 'data' AND jsonb_typeof(envelope->'data') <> 'object')
       OR envelope ? 'data_base64' THEN
        RAISE EXCEPTION 'Invalid structured CloudEvent' USING ERRCODE='22023';
    END IF;
    SELECT jsonb_object_agg(key,value) INTO accepted FROM jsonb_each(envelope) WHERE value <> 'null'::jsonb;
    -- Serialize cluster publications and rule updates before allocating a position.
    PERFORM pg_advisory_xact_lock(hashtextextended('event-rule:platform',0));
    digest := sha256(convert_to(accepted->>'source','UTF8') || decode('00','hex') || convert_to(accepted->>'id','UTF8'));
    SELECT r.* INTO receipt FROM {schema}.event_bus_receipt r WHERE r.scope='PLATFORM' AND r.identity_digest=digest;
    IF FOUND THEN
        IF receipt.source <> ((accepted->>'source') COLLATE "C") OR receipt.ce_id <> ((accepted->>'id') COLLATE "C") THEN
            RAISE EXCEPTION 'Event identity digest collision' USING ERRCODE='XX000';
        END IF;
        SELECT e.payload INTO STRICT original FROM {schema}.event_bus_readable e WHERE e.event_log_id=receipt.event_log_id;
        RETURN QUERY SELECT CASE WHEN ('{"datacontenttype":"application/json"}'::jsonb || original)
            = ('{"datacontenttype":"application/json"}'::jsonb || accepted) THEN 'duplicate' ELSE 'conflict' END,
            receipt.event_id, receipt.event_log_id;
        RETURN;
    END IF;
    INSERT INTO {schema}.event_log AS l(scope,bus,source,payload)
        VALUES ('PLATFORM','default',accepted->>'source',accepted)
        RETURNING l.event_id,l.event_log_id INTO receipt.event_id,receipt.event_log_id;
    INSERT INTO {schema}.event_bus_receipt(scope,bus,source,ce_id,identity_digest,event_id,event_log_id)
        VALUES ('PLATFORM','default',accepted->>'source',accepted->>'id',digest,receipt.event_id,receipt.event_log_id);
    INSERT INTO {schema}.event_bus_pending(event_log_id) VALUES (receipt.event_log_id);
    PERFORM pg_notify('event_bus','{}');
    RETURN QUERY SELECT 'accepted'::text,receipt.event_id,receipt.event_log_id;
END $$;
REVOKE ALL ON FUNCTION {schema}.event_bus_publish_platform(jsonb) FROM PUBLIC;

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
        INSERT INTO {schema}.event_log_archive(event_log_id,event_id,bus,organization_id,received_at,source,payload,scope)
            SELECT l.event_log_id,l.event_id,l.bus,l.organization_id,l.received_at,l.source,l.payload,l.scope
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
