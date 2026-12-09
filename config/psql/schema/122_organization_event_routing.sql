-- Earlier matchers drain pending work without seeing organization subscriptions.
-- Earlier dispatchers cannot validate a pin after the target registry ownership upgrade.
CREATE OR REPLACE FUNCTION {schema}.require_organization_event_worker() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='DELETE' THEN
        IF EXISTS (
            SELECT FROM {schema}.event_log e JOIN {schema}.event_rule r
                ON r.organization_id=e.organization_id AND r.scope='ORGANIZATION'
            WHERE e.event_log_id=OLD.event_log_id
        ) THEN
            RAISE EXCEPTION 'Matching organization subscriptions requires an organization event worker'
                USING ERRCODE='feature_not_supported';
        END IF;
        RETURN OLD;
    END IF;
    IF OLD.target ? 'binding_digest' OR EXISTS (
        SELECT FROM {schema}.event_rule WHERE id=OLD.rule_id AND scope='ORGANIZATION'
    ) THEN
        RAISE EXCEPTION 'Dispatching organization subscriptions requires an organization event worker'
            USING ERRCODE='feature_not_supported';
    END IF;
    RETURN NEW;
END $$;

CREATE OR REPLACE TRIGGER require_organization_event_matcher BEFORE DELETE ON {schema}.event_bus_pending
    FOR EACH ROW WHEN (current_setting('marie.organization_event_worker', true) IS DISTINCT FROM 'on')
    EXECUTE FUNCTION {schema}.require_organization_event_worker();
CREATE OR REPLACE TRIGGER require_organization_event_dispatcher BEFORE UPDATE OF status ON {schema}.event_delivery
    FOR EACH ROW WHEN (current_setting('marie.organization_event_worker', true) IS DISTINCT FROM 'on')
    EXECUTE FUNCTION {schema}.require_organization_event_worker();
