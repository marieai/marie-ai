-- Commit enum extension before installing functions that use the new value.
ALTER TYPE {schema}.job_state ADD VALUE IF NOT EXISTS 'suspended';
