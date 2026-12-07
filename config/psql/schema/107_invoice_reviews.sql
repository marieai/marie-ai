CREATE TABLE IF NOT EXISTS {schema}.invoice_tenant_grant (
    tenant_id text PRIMARY KEY,
    enabled boolean NOT NULL DEFAULT true,
    synced_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    epoch bigint NOT NULL DEFAULT 1,
    max_parked integer NOT NULL DEFAULT 100 CHECK (max_parked > 0),
    max_stored_bytes bigint NOT NULL DEFAULT 1073741824 CHECK (max_stored_bytes > 0),
    max_model_tokens bigint NOT NULL DEFAULT 10000000 CHECK (max_model_tokens >= 0),
    charged_tokens bigint NOT NULL DEFAULT 0 CHECK (charged_tokens >= 0)
);
CREATE TABLE IF NOT EXISTS {schema}.invoice_document_grant (
    tenant_id text NOT NULL REFERENCES {schema}.invoice_tenant_grant,
    document_id text NOT NULL,
    enabled boolean NOT NULL DEFAULT true,
    synced_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    epoch bigint NOT NULL DEFAULT 1,
    PRIMARY KEY (tenant_id,document_id)
);
CREATE TABLE IF NOT EXISTS {schema}.invoice_reviewer_grant (
    tenant_id text NOT NULL, document_id text NOT NULL, issuer text NOT NULL, subject text NOT NULL,
    enabled boolean NOT NULL DEFAULT true,
    synced_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id,document_id,issuer,subject),
    FOREIGN KEY (tenant_id,document_id) REFERENCES {schema}.invoice_document_grant
);
CREATE OR REPLACE FUNCTION {schema}.invoice_grant_epoch() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.epoch := OLD.epoch + (OLD.enabled AND NOT NEW.enabled)::int;
    RETURN NEW;
END
$$;
CREATE OR REPLACE TRIGGER invoice_tenant_epoch BEFORE UPDATE ON {schema}.invoice_tenant_grant
    FOR EACH ROW EXECUTE FUNCTION {schema}.invoice_grant_epoch();
CREATE OR REPLACE TRIGGER invoice_document_epoch BEFORE UPDATE ON {schema}.invoice_document_grant
    FOR EACH ROW EXECUTE FUNCTION {schema}.invoice_grant_epoch();

CREATE TABLE IF NOT EXISTS {schema}.invoice_workflow (
    job_id uuid PRIMARY KEY REFERENCES {schema}.job(id) ON DELETE CASCADE,
    dag_id uuid NOT NULL UNIQUE REFERENCES {schema}.dag(id) ON DELETE CASCADE,
    consumer_job_id uuid NOT NULL UNIQUE REFERENCES {schema}.job(id) ON DELETE CASCADE,
    tenant_id text NOT NULL, document_id text NOT NULL,
    tenant_epoch bigint NOT NULL, document_epoch bigint NOT NULL,
    input_version text NOT NULL, input_digest text NOT NULL CHECK (input_digest ~ '^[0-9a-f]{64}$'),
    input_bytes bigint NOT NULL CHECK (input_bytes > 0), image_digest text NOT NULL,
    workflow_deadline timestamptz NOT NULL, cancel_requested_at timestamptz,
    replacements int NOT NULL DEFAULT 0 CHECK (replacements BETWEEN 0 AND 1),
    disposition text CHECK (disposition IN ('no_tool','denied','published')),
    FOREIGN KEY (tenant_id,document_id) REFERENCES {schema}.invoice_document_grant
);
CREATE INDEX IF NOT EXISTS invoice_input_versions ON {schema}.invoice_workflow(tenant_id,input_version,input_digest);
CREATE TABLE IF NOT EXISTS {schema}.invoice_review (
    review_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id uuid NOT NULL UNIQUE REFERENCES {schema}.invoice_workflow ON DELETE CASCADE,
    generation int NOT NULL DEFAULT 1 CHECK (generation = 1),
    origin_attempt uuid NOT NULL, origin_node text NOT NULL,
    checkpoint bytea NOT NULL CHECK (octet_length(checkpoint) BETWEEN 1 AND 4194304),
    checkpoint_digest text NOT NULL CHECK (checkpoint_digest ~ '^[0-9a-f]{64}$'),
    interrupt_id text NOT NULL, tool_use_id text NOT NULL,
    proposal_digest text NOT NULL CHECK (proposal_digest ~ '^[0-9a-f]{64}$'),
    note text NOT NULL CHECK (octet_length(note) BETWEEN 1 AND 8192),
    destination text NOT NULL CHECK (destination = 'invoice-note'),
    expires_at timestamptz NOT NULL, created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    decision text CHECK (decision IN ('approve','deny')), issuer text, subject text,
    idempotency_key text, decided_at timestamptz, consumed_at timestamptz
);
CREATE TABLE IF NOT EXISTS {schema}.invoice_receipt (
    receipt_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL, dag_id uuid NOT NULL, job_id uuid NOT NULL,
    review_id uuid NOT NULL REFERENCES {schema}.invoice_review ON DELETE CASCADE,
    generation int NOT NULL, proposal_digest text NOT NULL, tool_use_id text NOT NULL,
    destination text NOT NULL CHECK (destination = 'invoice-note'), note text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (tenant_id,job_id,generation,tool_use_id,proposal_digest),
    UNIQUE (tenant_id,dag_id,job_id,destination)
);
CREATE TABLE IF NOT EXISTS {schema}.invoice_consumption (
    tenant_id text NOT NULL, dag_id uuid NOT NULL, job_id uuid NOT NULL REFERENCES {schema}.invoice_workflow ON DELETE CASCADE,
    destination text NOT NULL CHECK (destination = 'invoice-note'), result jsonb NOT NULL,
    consumed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id,dag_id,job_id,destination)
);
CREATE TABLE IF NOT EXISTS {schema}.invoice_cleanup (
    attempt_id uuid PRIMARY KEY, job_id uuid NOT NULL REFERENCES {schema}.invoice_workflow ON DELETE CASCADE,
    node_id text NOT NULL, requested_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    quarantined_at timestamptz, acknowledged_at timestamptz
);
CREATE INDEX IF NOT EXISTS invoice_node_cleanup ON {schema}.invoice_cleanup(node_id,job_id)
    WHERE acknowledged_at IS NULL;

-- Older schedulers can still observe the lane. Only the dedicated repository
-- can activate, renew or complete its jobs. Ordinary cancellation still fences
-- the attempt and durably requests cleanup in the cancelling transaction.
CREATE OR REPLACE FUNCTION {schema}.fence_invoice_job() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF current_setting('marie.invoice_transition',true) = 'on' THEN RETURN NEW; END IF;
    IF current_setting('marie.invoice_cancel',true)='on' AND NEW.state='cancelled'
       AND OLD.state IN ('created','active','resume_ready','waiting_review') THEN
        IF OLD.run_attempt_id IS NOT NULL AND OLD.run_owner IS NOT NULL THEN
            INSERT INTO {schema}.invoice_cleanup(attempt_id,job_id,node_id)
                VALUES (OLD.run_attempt_id,OLD.id,OLD.run_owner) ON CONFLICT DO NOTHING;
            UPDATE {schema}.job_attempt SET attempt_state='cancelled',terminal_at=clock_timestamp(),
                terminal_status='cancelled',terminal_work_state='cancelled',terminal_accepted=true
                WHERE run_attempt_id=OLD.run_attempt_id AND terminal_at IS NULL;
        END IF;
        NEW.lease_owner:=NULL; NEW.lease_expires_at:=NULL; NEW.run_owner:=NULL;
        NEW.run_attempt_id:=NULL; NEW.run_lease_expires_at:=NULL;
        RETURN NEW;
    END IF;
    RETURN NULL;
END
$$;
CREATE OR REPLACE TRIGGER invoice_job_fence BEFORE UPDATE OF state, lease_owner, run_owner, run_lease_expires_at ON {schema}.job
    FOR EACH ROW WHEN (OLD.policy = 'durable_invoice_review') EXECUTE FUNCTION {schema}.fence_invoice_job();

-- Serialize generic single-job / DAG cancellation with dedicated transitions.
CREATE OR REPLACE FUNCTION {schema}.cancel_invoice_workflow(p_dag uuid) RETURNS integer
LANGUAGE plpgsql AS $$
DECLARE
    w {schema}.invoice_workflow%ROWTYPE;
    updated int;
    previous_cancel text := current_setting('marie.invoice_cancel', true);
BEGIN
    SELECT * INTO w FROM {schema}.invoice_workflow WHERE dag_id=p_dag;
    IF NOT FOUND THEN RETURN 0; END IF;
    PERFORM 1 FROM {schema}.invoice_tenant_grant WHERE tenant_id=w.tenant_id FOR UPDATE;
    PERFORM 1 FROM {schema}.invoice_document_grant WHERE tenant_id=w.tenant_id AND document_id=w.document_id FOR UPDATE;
    PERFORM 1 FROM {schema}.dag WHERE id=p_dag FOR UPDATE;
    PERFORM 1 FROM {schema}.job WHERE dag_id=p_dag ORDER BY job_level,id FOR UPDATE;
    IF NOT EXISTS (SELECT FROM {schema}.job WHERE dag_id=p_dag AND state IN ('active','created','waiting_review','resume_ready')) THEN
        RETURN 0;
    END IF;
    UPDATE {schema}.invoice_workflow SET cancel_requested_at=COALESCE(cancel_requested_at,clock_timestamp()) WHERE dag_id=p_dag;
    PERFORM set_config('marie.invoice_cancel','on',true);
    -- The fence trigger closes each active attempt and writes its cleanup row.
    UPDATE {schema}.job SET state='cancelled',completed_on=clock_timestamp()
        WHERE dag_id=p_dag AND state IN ('active','created','waiting_review','resume_ready');
    GET DIAGNOSTICS updated = ROW_COUNT;
    PERFORM set_config('marie.invoice_cancel',COALESCE(previous_cancel,''),true);
    UPDATE {schema}.dag SET state='cancelled',completed_on=clock_timestamp() WHERE id=p_dag;
    RETURN updated;
END
$$;
