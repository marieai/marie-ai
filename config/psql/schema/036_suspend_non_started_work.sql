CREATE OR REPLACE FUNCTION {schema}.suspend_non_started_work()
RETURNS void
LANGUAGE plpgsql
AS $$
DECLARE
    dag_count  INTEGER;
    job_count  INTEGER;
BEGIN
    -- Suspend non-started DAGs
    UPDATE {schema}.dag
    SET
        state = 'suspended'
    WHERE state IN ('created', 'pending')
      AND NOT EXISTS (
          SELECT 1 FROM {schema}.job j
          WHERE j.dag_id = {schema}.dag.id AND j.current_suspension_id IS NOT NULL
      );
    GET DIAGNOSTICS dag_count = ROW_COUNT;

    -- Suspend non-started jobs
    UPDATE {schema}.job
    SET
        state = 'suspended'
    WHERE state = 'created' AND current_suspension_id IS NULL
      AND NOT EXISTS (
          SELECT 1 FROM {schema}.job durable
          WHERE durable.dag_id = {schema}.job.dag_id
            AND durable.current_suspension_id IS NOT NULL
      );
    GET DIAGNOSTICS job_count = ROW_COUNT;

    RAISE NOTICE 'Suspended % DAG(s) and % job(s).', dag_count, job_count;
END;
$$
