-- Commit these additions before installing queries that use the new values.
ALTER TYPE {schema}.job_state ADD VALUE IF NOT EXISTS 'waiting_review' BEFORE 'completed';
ALTER TYPE {schema}.job_state ADD VALUE IF NOT EXISTS 'resume_ready' BEFORE 'completed';
