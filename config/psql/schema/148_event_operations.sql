-- Coalesce repeated changes in one transaction. No event bodies or credentials on LISTEN.
CREATE OR REPLACE FUNCTION {schema}.notify_event_activity() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.organization_id IS NOT NULL THEN
        PERFORM pg_notify('event_activity', NEW.organization_id::text);
    END IF;
    RETURN NULL;
END $$;

DROP TRIGGER IF EXISTS event_received_activity ON {schema}.event_bus_receipt;
CREATE TRIGGER event_received_activity AFTER INSERT ON {schema}.event_bus_receipt
    FOR EACH ROW EXECUTE FUNCTION {schema}.notify_event_activity();
DROP TRIGGER IF EXISTS event_delivery_activity ON {schema}.event_delivery;
CREATE TRIGGER event_delivery_activity AFTER INSERT OR UPDATE OF status ON {schema}.event_delivery
    FOR EACH ROW EXECUTE FUNCTION {schema}.notify_event_activity();

CREATE INDEX IF NOT EXISTS event_delivery_status_org
    ON {schema}.event_delivery(organization_id, status, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS event_log_org_time
    ON {schema}.event_log(organization_id, received_at DESC, event_log_id DESC) WHERE bus='default';

-- Matching can finish without producing a delivery. Refresh the pending flag too.
CREATE OR REPLACE FUNCTION {schema}.notify_event_matching() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    PERFORM pg_notify('event_activity', org::text)
    FROM (
        SELECT DISTINCT r.organization_id AS org
        FROM matched_events m JOIN {schema}.event_bus_receipt r USING (event_log_id)
        WHERE r.organization_id IS NOT NULL
    ) affected;
    RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS event_matching_activity ON {schema}.event_bus_pending;
CREATE TRIGGER event_matching_activity AFTER DELETE ON {schema}.event_bus_pending
    REFERENCING OLD TABLE AS matched_events
    FOR EACH STATEMENT EXECUTE FUNCTION {schema}.notify_event_matching();
