-- Revision 111 can drain an unmatched platform event or acknowledge a messaging
-- target as a log delivery. Reject those writes from workers predating scope.
CREATE OR REPLACE FUNCTION {schema}.require_scoped_event_worker() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' AND NOT EXISTS (
        SELECT FROM {schema}.event_log WHERE event_log_id=OLD.event_log_id AND scope='PLATFORM'
    ) THEN
        RETURN OLD;
    END IF;
    RAISE EXCEPTION 'This operation requires a scoped event worker'
        USING ERRCODE='0A000', HINT='Stop older gateways sharing this database.';
END $$;

CREATE OR REPLACE TRIGGER require_scoped_event_matcher BEFORE DELETE ON {schema}.event_bus_pending
    FOR EACH ROW WHEN (current_setting('marie.scoped_event_worker', true) IS DISTINCT FROM 'on')
    EXECUTE FUNCTION {schema}.require_scoped_event_worker();

CREATE OR REPLACE TRIGGER require_scoped_messaging_worker BEFORE UPDATE OF status ON {schema}.event_delivery
    FOR EACH ROW WHEN (OLD.target->>'type'='messaging' AND (OLD.status='in_flight' OR NEW.status='in_flight')
        AND current_setting('marie.scoped_event_worker', true) IS DISTINCT FROM 'on')
    EXECUTE FUNCTION {schema}.require_scoped_event_worker();
