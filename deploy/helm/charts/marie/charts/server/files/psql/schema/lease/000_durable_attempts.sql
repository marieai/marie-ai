-- Durable run attempt identity and skipped terminal-success support.
--
-- This must sort before 002_activate_from_lease.sql because activation assigns
-- run_attempt_id when an acquisition lease is promoted to an active run lease.

ALTER TABLE {schema}.job
  ADD COLUMN IF NOT EXISTS run_attempt_id UUID;

ALTER TABLE {schema}.job_history
  ADD COLUMN IF NOT EXISTS run_attempt_id UUID;

ALTER TYPE {schema}.job_state ADD VALUE IF NOT EXISTS 'skipped';

UPDATE {schema}.job
SET run_attempt_id = gen_random_uuid()
WHERE state::text = 'active'
  AND run_owner IS NOT NULL
  AND run_attempt_id IS NULL
  AND data->'metadata'->>'on' ~ '^(noop|branch|switch|merger|guardrail)://';

UPDATE {schema}.job
SET state                = 'retry',
    lease_owner          = NULL,
    lease_expires_at     = NULL,
    run_owner            = NULL,
    run_attempt_id       = NULL,
    run_lease_expires_at = NULL
WHERE state::text = 'active'
  AND run_attempt_id IS NULL;
