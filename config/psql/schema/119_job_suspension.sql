ALTER TABLE {schema}.job
    ADD COLUMN IF NOT EXISTS session_id uuid,
    ADD COLUMN IF NOT EXISTS suspension_generation integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS continuation_pending boolean NOT NULL DEFAULT false;
-- Existing jobs are assigned a session on activation, without rewriting the table.
ALTER TABLE {schema}.job ALTER COLUMN session_id SET DEFAULT gen_random_uuid();

CREATE TABLE IF NOT EXISTS {schema}.job_suspension (
    id uuid PRIMARY KEY,
    job_id uuid NOT NULL REFERENCES {schema}.job(id) ON DELETE CASCADE,
    dag_id uuid NOT NULL REFERENCES {schema}.dag(id) ON DELETE CASCADE,
    session_id uuid NOT NULL,
    generation integer NOT NULL CHECK (generation > 0),
    run_attempt_id uuid NOT NULL REFERENCES {schema}.job_attempt(run_attempt_id),
    run_owner text NOT NULL,
    organization_id uuid NOT NULL,
    tenant_id uuid NOT NULL,
    workspace_id uuid,
    reason text NOT NULL CHECK (reason IN
        ('human_approval','external_event','timer','webhook','external_dependency','manual_pause')),
    state text NOT NULL DEFAULT 'waiting' CHECK (state IN ('waiting','resumed','cancelled','expired')),
    checkpoint bytea NOT NULL CHECK (octet_length(checkpoint) <= 1048576),
    request_digest text NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
    wait_pattern jsonb NOT NULL CHECK (jsonb_typeof(wait_pattern)='object'),
    interrupt jsonb NOT NULL CHECK (jsonb_typeof(interrupt)='object'),
    proposal jsonb NOT NULL CHECK (jsonb_typeof(proposal)='object'),
    wake_at timestamptz,
    timer_emitted_at timestamptz,
    expires_at timestamptz NOT NULL,
    cleanup_confirmed_at timestamptz,
    cleanup_checked_at timestamptz,
    resume_event jsonb,
    resumed_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    closed_at timestamptz,
    UNIQUE(job_id,generation),
    UNIQUE(run_attempt_id),
    FOREIGN KEY(tenant_id,organization_id) REFERENCES marie_runtime.tenant(id,organization_id),
    CHECK (workspace_id IS NULL OR workspace_id <> '00000000-0000-0000-0000-000000000000'),
    CHECK ((resume_event IS NULL)=(resumed_at IS NULL)),
    CHECK ((reason='timer')=(wake_at IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS job_suspension_expiry ON {schema}.job_suspension(expires_at)
    WHERE state IN ('waiting','resumed');
CREATE INDEX IF NOT EXISTS job_suspension_timer ON {schema}.job_suspension(wake_at)
    WHERE reason='timer' AND state='waiting';
CREATE INDEX IF NOT EXISTS job_suspension_cleanup ON {schema}.job_suspension(run_attempt_id)
    WHERE cleanup_confirmed_at IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS job_suspension_wake_identity ON {schema}.job_suspension
    (job_id,(resume_event->>'source'),(resume_event->>'id')) WHERE resume_event IS NOT NULL;

CREATE OR REPLACE FUNCTION {schema}.invalidate_job_suspension()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.state='suspended' AND NEW.state NOT IN
       ('suspended','created','cancelled','failed','expired','skipped') THEN
        RAISE EXCEPTION 'A durable suspension cannot transition directly to %',NEW.state USING ERRCODE='55000';
    END IF;
    IF NEW.state IN ('created','retry','active') AND EXISTS (
        SELECT 1 FROM {schema}.job_suspension WHERE job_id=OLD.id AND cleanup_confirmed_at IS NULL
    ) THEN
        RAISE EXCEPTION 'Suspended execution cleanup is not confirmed' USING ERRCODE='55000';
    END IF;
    IF OLD.state='suspended' AND NEW.state='created'
       AND NEW.created_on IS NOT DISTINCT FROM OLD.created_on
       AND current_setting('marie.suspension_resume',true) IS DISTINCT FROM 'on' THEN
        RAISE EXCEPTION 'A durable suspension requires an authorized event' USING ERRCODE='55000';
    END IF;
    IF NEW.state IN ('cancelled','failed','expired','skipped')
       OR NEW.created_on IS DISTINCT FROM OLD.created_on
       OR (NEW.state='created' AND OLD.state<>'suspended' AND NEW.started_on IS NULL AND OLD.started_on IS NOT NULL) THEN
        UPDATE {schema}.job_suspension
        SET state=CASE WHEN NEW.state='expired' THEN 'expired' ELSE 'cancelled' END,
            closed_at=clock_timestamp()
        WHERE job_id=OLD.id AND generation=OLD.suspension_generation AND state IN ('waiting','resumed');
        NEW.continuation_pending := false;
        IF NEW.state='created' THEN
            NEW.session_id := gen_random_uuid();
        END IF;
    END IF;
    RETURN NEW;
END
$$;
CREATE OR REPLACE TRIGGER durable_suspension_invalidation
BEFORE UPDATE OF state,created_on,started_on ON {schema}.job
FOR EACH ROW WHEN (OLD.suspension_generation > 0)
EXECUTE FUNCTION {schema}.invalidate_job_suspension();
