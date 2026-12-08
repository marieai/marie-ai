-- The public Studio inbox can be installed after the scheduler. Only typed
-- scheduler review jobs have an inbox item to close when their run ends.
CREATE OR REPLACE FUNCTION {schema}.close_scheduled_review()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE' THEN
        -- Some older operator reset functions clear the attempt without changing
        -- created_on. A fresh run of this node must get a fresh review identity.
        IF NEW.state = 'created' AND NEW.created_on <= OLD.created_on THEN
            NEW.created_on := greatest(clock_timestamp(), OLD.created_on + interval '1 microsecond');
        END IF;
    END IF;

    IF to_regclass('marie_studio.hitl_request') IS NOT NULL THEN
        UPDATE marie_studio.hitl_request
           SET status = 'cancelled', updated_at = clock_timestamp()
         WHERE job_id = OLD.id AND dag_id = OLD.dag_id AND node_task_id = OLD.id::text
           AND status IN ('pending', 'in_review')
           AND request_payload->>'method' = OLD.data#>>'{metadata,op_params,hitl,method}'
           AND context_data @> jsonb_build_object(
                'source_kind', 'scheduled_job',
                'job_created_at_us', (extract(epoch FROM OLD.created_on) * 1000000)::bigint
           );
    END IF;

    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END
$$;

CREATE OR REPLACE TRIGGER scheduled_hitl_job_transition
BEFORE UPDATE OF state, created_on ON {schema}.job
FOR EACH ROW WHEN (
    OLD.data#>>'{metadata,op_params,hitl,method}' IN ('HITL_APPROVAL','HITL_CORRECTION')
    AND (OLD.created_on IS DISTINCT FROM NEW.created_on OR
         (OLD.state IS DISTINCT FROM NEW.state AND NEW.state IN
          ('created','completed','cancelled','failed','expired','skipped')))
)
EXECUTE FUNCTION {schema}.close_scheduled_review();

CREATE OR REPLACE TRIGGER scheduled_hitl_job_delete
BEFORE DELETE ON {schema}.job
FOR EACH ROW WHEN (OLD.data#>>'{metadata,op_params,hitl,method}' IN ('HITL_APPROVAL','HITL_CORRECTION'))
EXECUTE FUNCTION {schema}.close_scheduled_review();
