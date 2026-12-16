-- The audit trigger copies the authenticated organization on every job write.
-- Existing history must remain unattributed when its original owner is unknown.
ALTER TABLE {schema}.job_history ADD COLUMN IF NOT EXISTS organization_id uuid;
