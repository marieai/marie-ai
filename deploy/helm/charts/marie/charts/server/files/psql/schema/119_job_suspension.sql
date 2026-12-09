ALTER TABLE {schema}.job
    ADD COLUMN IF NOT EXISTS session_id uuid,
    ADD COLUMN IF NOT EXISTS current_suspension_id uuid,
    ADD COLUMN IF NOT EXISTS continuation_pending boolean NOT NULL DEFAULT false;
-- Existing jobs are assigned a session on activation, without rewriting the table.
ALTER TABLE {schema}.job ALTER COLUMN session_id SET DEFAULT gen_random_uuid();

CREATE TABLE IF NOT EXISTS {schema}.job_suspension (
    id uuid PRIMARY KEY,
    job_id uuid NOT NULL REFERENCES {schema}.job(id) ON DELETE CASCADE,
    dag_id uuid NOT NULL REFERENCES {schema}.dag(id) ON DELETE CASCADE,
    session_id uuid NOT NULL,
    run_attempt_id uuid NOT NULL REFERENCES {schema}.job_attempt(run_attempt_id),
    run_owner text NOT NULL,
    organization_id uuid NOT NULL,
    legacy_checkpoint_context jsonb,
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
    UNIQUE(run_attempt_id),
    FOREIGN KEY(organization_id) REFERENCES marie_runtime.organization(id),
    CHECK ((resume_event IS NULL)=(resumed_at IS NULL)),
    CHECK ((reason='timer')=(wake_at IS NOT NULL))
);
-- Preserve the authenticated inputs of already-sealed checkpoints and reconnect
-- only the last live wait in the same session. Reset and terminal jobs stay clear.
DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_attribute WHERE attrelid='{schema}.job_suspension'::regclass
               AND attname='generation' AND NOT attisdropped) THEN
        DROP TRIGGER IF EXISTS durable_suspension_invalidation ON {schema}.job;
        ALTER TABLE {schema}.job_suspension ADD COLUMN legacy_checkpoint_context jsonb;
        UPDATE {schema}.job_suspension SET legacy_checkpoint_context=jsonb_build_object(
            'generation',generation,'tenant_id',tenant_id,'workspace_id',workspace_id);
        UPDATE {schema}.job j SET current_suspension_id=s.id
        FROM {schema}.job_suspension s
        WHERE j.id=s.job_id AND j.session_id=s.session_id AND j.suspension_generation=s.generation
          AND j.state IN ('suspended','created','active','retry') AND s.state IN ('waiting','resumed');
        ALTER TABLE {schema}.job_suspension DROP COLUMN generation,
            DROP COLUMN tenant_id, DROP COLUMN workspace_id,
            ADD FOREIGN KEY (organization_id) REFERENCES marie_runtime.organization(id);
        BEGIN
            ALTER TABLE {schema}.job DROP COLUMN suspension_generation RESTRICT;
        EXCEPTION WHEN dependent_objects_still_exist THEN
            -- Existing views can expose this column through SELECT *.
            COMMENT ON COLUMN {schema}.job.suspension_generation IS
                'Retired counter retained for dependent views. Use current_suspension_id.';
            RAISE NOTICE 'Keeping retired job.suspension_generation for dependent objects';
        END;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='{schema}.job'::regclass
                   AND conname='job_current_suspension_fk') THEN
        ALTER TABLE {schema}.job ADD CONSTRAINT job_current_suspension_fk
            FOREIGN KEY(current_suspension_id) REFERENCES {schema}.job_suspension(id);
    END IF;
END $$;
CREATE INDEX IF NOT EXISTS job_suspension_job ON {schema}.job_suspension(job_id);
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
    IF OLD.current_suspension_id IS NOT NULL AND OLD.state='suspended' AND NEW.state NOT IN
       ('suspended','created','cancelled','failed','expired','skipped') THEN
        RAISE EXCEPTION 'A durable suspension cannot transition directly to %',NEW.state USING ERRCODE='55000';
    END IF;
    IF NEW.state IN ('created','retry','active') AND EXISTS (
        SELECT 1 FROM {schema}.job_suspension WHERE job_id=OLD.id AND cleanup_confirmed_at IS NULL
    ) THEN
        RAISE EXCEPTION 'Suspended execution cleanup is not confirmed' USING ERRCODE='55000';
    END IF;
    IF OLD.current_suspension_id IS NOT NULL AND OLD.state='suspended' AND NEW.state='created'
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
        WHERE job_id=OLD.id AND id=OLD.current_suspension_id AND state IN ('waiting','resumed');
        NEW.current_suspension_id := NULL;
        NEW.continuation_pending := false;
        IF NEW.state='created' THEN
            NEW.session_id := gen_random_uuid();
        END IF;
    END IF;
    IF NEW.state='completed' THEN
        NEW.current_suspension_id := NULL;
        NEW.continuation_pending := false;
    END IF;
    RETURN NEW;
END
$$;
CREATE OR REPLACE TRIGGER durable_suspension_invalidation
BEFORE UPDATE OF state,created_on,started_on ON {schema}.job
FOR EACH ROW WHEN (OLD.current_suspension_id IS NOT NULL OR OLD.created_on IS DISTINCT FROM NEW.created_on
               OR (OLD.state IN ('completed','failed','cancelled','expired','skipped')
                   AND NEW.state IN ('created','retry','active')))
EXECUTE FUNCTION {schema}.invalidate_job_suspension();
