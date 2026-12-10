CREATE INDEX IF NOT EXISTS job_u_owned_renewal_idx
    ON {schema}.job (run_owner, (COALESCE(run_lease_expires_at, 'epoch'::timestamptz)), id)
    WHERE state = 'active' AND run_attempt_id IS NOT NULL;
