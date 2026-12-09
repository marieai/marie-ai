-- A published tool artifact and its replay receipt share one commit.
CREATE TABLE IF NOT EXISTS {schema}.job_tool_effect (
    id uuid PRIMARY KEY,
    suspension_id uuid NOT NULL REFERENCES {schema}.job_suspension(id) ON DELETE CASCADE,
    job_id uuid NOT NULL REFERENCES {schema}.job(id) ON DELETE CASCADE,
    session_id uuid NOT NULL,
    run_attempt_id uuid NOT NULL REFERENCES {schema}.job_attempt(run_attempt_id),
    tool_use_id text NOT NULL,
    receipt jsonb NOT NULL CHECK (jsonb_typeof(receipt)='object'),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(job_id,session_id,tool_use_id)
);
