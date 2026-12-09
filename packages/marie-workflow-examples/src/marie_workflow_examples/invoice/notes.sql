-- Install only for the durable invoice example, in the scheduler database.
BEGIN;
CREATE SCHEMA IF NOT EXISTS marie_workflow_examples;
CREATE TABLE IF NOT EXISTS marie_workflow_examples.invoice_note (
    id uuid PRIMARY KEY,
    job_id uuid NOT NULL REFERENCES marie_scheduler.job(id) ON DELETE CASCADE,
    session_id uuid NOT NULL,
    suspension_id uuid NOT NULL,
    run_attempt_id uuid NOT NULL,
    tool_use_id text NOT NULL,
    note text NOT NULL,
    published_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (job_id, session_id, tool_use_id)
);
COMMIT;
