-- Retire the revision 137 projection. The runtime retains thread and message
-- history and each job keeps its original DAG and message reference.
DROP INDEX IF EXISTS {schema}.dag_agent_session_idx;
ALTER TABLE {schema}.dag
    DROP COLUMN IF EXISTS agent_session_id,
    DROP COLUMN IF EXISTS agent_turn_job_id;
