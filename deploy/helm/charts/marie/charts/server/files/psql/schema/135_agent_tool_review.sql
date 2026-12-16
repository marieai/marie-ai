-- Close only the review for this suspension. A completed vote remains audit history
-- even if the job is cancelled before its resume event is delivered.
CREATE OR REPLACE FUNCTION {schema}.close_agent_tool_review()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' OR NEW.state IN ('expired', 'cancelled') THEN
        UPDATE marie_runtime.hitl_request
           SET status = CASE WHEN TG_OP = 'UPDATE' AND NEW.state = 'expired'
                             THEN 'timeout'::marie_runtime.hitl_request_status
                             ELSE 'cancelled'::marie_runtime.hitl_request_status END,
               updated_at = clock_timestamp()
         WHERE job_id = OLD.job_id AND dag_id = OLD.dag_id
           AND context_data->>'kind' = 'agent_tool'
           AND context_data->>'organization_id' = OLD.organization_id::text
           AND context_data->>'suspension_id' = OLD.id::text
           AND status IN ('pending', 'in_review');
    END IF;
    RETURN NULL;
END
$$;

CREATE OR REPLACE TRIGGER close_agent_tool_review
AFTER UPDATE OF state OR DELETE ON {schema}.job_suspension
FOR EACH ROW WHEN (OLD.proposal->>'kind' = 'agent_tool')
EXECUTE FUNCTION {schema}.close_agent_tool_review();

-- Carry pre-upgrade requests forward without reopening a settled decision.
UPDATE marie_runtime.hitl_request r
   SET timeout_at = s.expires_at,
       status = CASE s.state
           WHEN 'expired' THEN 'timeout'::marie_runtime.hitl_request_status
           WHEN 'cancelled' THEN 'cancelled'::marie_runtime.hitl_request_status
           ELSE r.status END,
       updated_at = clock_timestamp()
  FROM {schema}.job_suspension s
 WHERE r.job_id = s.job_id AND r.dag_id = s.dag_id
   AND s.proposal->>'kind' = 'agent_tool'
   AND r.context_data->>'kind' = 'agent_tool'
   AND r.context_data->>'organization_id' = s.organization_id::text
   AND r.context_data->>'suspension_id' = s.id::text
   AND r.status IN ('pending', 'in_review')
   AND (r.timeout_at IS NULL OR s.state IN ('expired', 'cancelled'));
