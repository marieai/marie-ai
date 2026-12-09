-- An earlier scheduler bootstrap installed a different review record layout.
DO $$
BEGIN
    IF to_regclass('marie_scheduler.hitl_request') IS NOT NULL
       OR to_regclass('marie_scheduler.hitl_response') IS NOT NULL
       OR to_regclass('marie_scheduler.hitl_notification') IS NOT NULL
       OR to_regclass('marie_scheduler.hitl_metrics') IS NOT NULL THEN
        RAISE EXCEPTION 'Legacy scheduler review tables require the explicit shared identity and HITL handoff before bootstrap';
    END IF;
END $$;

CREATE SCHEMA IF NOT EXISTS marie_runtime;

DO $$ BEGIN
    CREATE TYPE marie_runtime.hitl_request_status AS ENUM (
        'pending', 'in_review', 'completed', 'auto_approved', 'timeout', 'escalated', 'cancelled'
    );
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE marie_runtime.hitl_request_type AS ENUM ('approval', 'correction', 'annotation', 'review', 'escalation');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE marie_runtime.hitl_priority AS ENUM ('low', 'medium', 'high', 'critical');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

CREATE TABLE IF NOT EXISTS marie_runtime.hitl_request (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID NOT NULL,
    dag_id UUID NOT NULL,
    node_task_id TEXT NOT NULL,
    request_type marie_runtime.hitl_request_type NOT NULL,
    status marie_runtime.hitl_request_status NOT NULL DEFAULT 'pending',
    priority marie_runtime.hitl_priority NOT NULL DEFAULT 'medium',
    assigned_user_ids UUID[],
    assigned_roles TEXT[],
    require_all_approval BOOLEAN NOT NULL DEFAULT false,
    title VARCHAR(500) NOT NULL,
    description TEXT,
    context_data JSONB NOT NULL DEFAULT '{}',
    request_payload JSONB NOT NULL DEFAULT '{}',
    approval_options JSONB,
    default_option TEXT,
    ui_config JSONB,
    timeout_at TIMESTAMPTZ,
    timeout_strategy VARCHAR(50),
    escalate_user_ids UUID[],
    confidence_score DOUBLE PRECISION,
    auto_approve_threshold DOUBLE PRECISION,
    auto_approved BOOLEAN NOT NULL DEFAULT false,
    response_data JSONB,
    responded_by UUID,
    responded_at TIMESTAMPTZ,
    feedback TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    response_time_seconds INTEGER,
    reminders_sent INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS hitl_request_job_id_dag_id_idx ON marie_runtime.hitl_request(job_id, dag_id);
CREATE INDEX IF NOT EXISTS hitl_request_status_priority_idx ON marie_runtime.hitl_request(status, priority);
CREATE INDEX IF NOT EXISTS hitl_request_assigned_user_ids_idx ON marie_runtime.hitl_request(assigned_user_ids);
CREATE INDEX IF NOT EXISTS hitl_request_timeout_at_idx ON marie_runtime.hitl_request(timeout_at);
CREATE INDEX IF NOT EXISTS hitl_request_created_at_idx ON marie_runtime.hitl_request(created_at);
CREATE INDEX IF NOT EXISTS hitl_request_node_task_id_idx ON marie_runtime.hitl_request(node_task_id);

CREATE TABLE IF NOT EXISTS marie_runtime.hitl_response (
    id BIGSERIAL PRIMARY KEY,
    request_id UUID NOT NULL REFERENCES marie_runtime.hitl_request(id) ON DELETE CASCADE ON UPDATE CASCADE,
    user_id UUID NOT NULL,
    user_name TEXT NOT NULL,
    user_email TEXT NOT NULL,
    decision VARCHAR(500),
    selected_options TEXT[],
    corrected_data JSONB,
    feedback TEXT,
    response_type VARCHAR(50) NOT NULL,
    ip_address VARCHAR(45),
    user_agent TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS hitl_response_request_id_idx ON marie_runtime.hitl_response(request_id);
CREATE INDEX IF NOT EXISTS hitl_response_user_id_idx ON marie_runtime.hitl_response(user_id);
CREATE INDEX IF NOT EXISTS hitl_response_created_at_idx ON marie_runtime.hitl_response(created_at);

CREATE TABLE IF NOT EXISTS marie_runtime.hitl_notification (
    id BIGSERIAL PRIMARY KEY,
    request_id UUID NOT NULL REFERENCES marie_runtime.hitl_request(id) ON DELETE CASCADE ON UPDATE CASCADE,
    channel VARCHAR(50) NOT NULL,
    recipient_user_id UUID,
    recipient_email TEXT,
    status VARCHAR(50) NOT NULL,
    error_message TEXT,
    notification_type VARCHAR(50) NOT NULL,
    message_id TEXT,
    sent_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    opened_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS hitl_notification_request_id_idx ON marie_runtime.hitl_notification(request_id);
CREATE INDEX IF NOT EXISTS hitl_notification_recipient_user_id_idx ON marie_runtime.hitl_notification(recipient_user_id);
CREATE INDEX IF NOT EXISTS hitl_notification_status_idx ON marie_runtime.hitl_notification(status);

CREATE TABLE IF NOT EXISTS marie_runtime.hitl_metrics (
    id BIGSERIAL PRIMARY KEY,
    date DATE NOT NULL UNIQUE,
    total_requests INTEGER NOT NULL DEFAULT 0,
    completed_requests INTEGER NOT NULL DEFAULT 0,
    auto_approved_requests INTEGER NOT NULL DEFAULT 0,
    timed_out_requests INTEGER NOT NULL DEFAULT 0,
    escalated_requests INTEGER NOT NULL DEFAULT 0,
    avg_response_time_seconds DOUBLE PRECISION,
    median_response_time_seconds DOUBLE PRECISION,
    p95_response_time_seconds DOUBLE PRECISION,
    critical_requests INTEGER NOT NULL DEFAULT 0,
    high_requests INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS hitl_metrics_date_idx ON marie_runtime.hitl_metrics(date);

CREATE OR REPLACE FUNCTION marie_runtime.set_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at := CURRENT_TIMESTAMP;
    RETURN NEW;
END $$;

CREATE OR REPLACE TRIGGER trigger_hitl_request_updated_at
    BEFORE UPDATE ON marie_runtime.hitl_request
    FOR EACH ROW EXECUTE FUNCTION marie_runtime.set_updated_at();
