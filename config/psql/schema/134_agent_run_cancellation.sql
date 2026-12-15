-- The runtime retains the operator's receipt independently of job history.
CREATE TABLE IF NOT EXISTS marie_runtime.agent_run_cancellation (
    organization_id uuid NOT NULL,
    job_id uuid NOT NULL,
    run_created_at timestamptz NOT NULL,
    run_attempt_id uuid,
    requested_by uuid NOT NULL,
    reason text NOT NULL CHECK (length(reason) BETWEEN 1 AND 500),
    requested_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (organization_id, job_id, run_created_at)
);
