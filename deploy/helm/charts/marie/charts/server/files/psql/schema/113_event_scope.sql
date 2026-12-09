CREATE UNIQUE INDEX IF NOT EXISTS event_platform_rule_name ON {schema}.event_rule(name) WHERE organization_id IS NULL;

CREATE INDEX IF NOT EXISTS event_platform_log_time ON {schema}.event_log(received_at DESC,event_log_id DESC)
    WHERE bus='default' AND organization_id IS NULL;
CREATE INDEX IF NOT EXISTS event_organization_log_time ON {schema}.event_log(organization_id,received_at DESC,event_log_id DESC)
    WHERE bus='default' AND organization_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS event_platform_archive_time ON {schema}.event_log_archive(received_at DESC,event_log_id DESC)
    WHERE organization_id IS NULL;

-- Only trusted deployment publishers may call this entry point.
CREATE OR REPLACE FUNCTION {schema}.event_bus_publish_platform(envelope jsonb)
RETURNS TABLE(status text,event_id uuid,event_log_id bigint)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    accepted jsonb := {schema}.event_bus_envelope(envelope);
BEGIN
    -- Serialize cluster publications and rule updates before allocating a position.
    PERFORM pg_advisory_xact_lock(hashtextextended('event-rule:platform',0));
    RETURN QUERY SELECT * FROM {schema}.event_bus_append(NULL,accepted);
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
        INSERT INTO {schema}.event_log_archive(event_log_id,event_id,organization_id,received_at,source,payload)
            SELECT l.event_log_id,l.event_id,l.organization_id,l.received_at,l.source,l.payload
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
