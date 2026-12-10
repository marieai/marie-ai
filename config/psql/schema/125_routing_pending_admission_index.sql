CREATE INDEX IF NOT EXISTS job_u_routing_pending_idx
    ON {schema}.job (dag_id)
    WHERE state IN ('created', 'retry') AND NOT llm_routing_ready;
