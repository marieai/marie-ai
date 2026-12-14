-- Shared execution history belongs to the runtime. A thread can outlive its jobs.
CREATE TABLE IF NOT EXISTS marie_runtime.agent_thread (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL,
    user_id uuid NOT NULL,
    title varchar(255),
    is_archived boolean NOT NULL DEFAULT false,
    pending_turn_id uuid UNIQUE,
    pending_job_id uuid UNIQUE,
    agent_snapshot bytea,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    last_message_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    FOREIGN KEY (organization_id, user_id)
        REFERENCES marie_runtime.organization_membership(organization_id, user_id) ON DELETE CASCADE,
    CHECK (pending_job_id IS NULL OR pending_turn_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS agent_thread_owner_idx
    ON marie_runtime.agent_thread(organization_id, user_id, is_archived, last_message_at DESC);

-- The user's message ID identifies the turn. A completed attempt contributes
-- tool outcomes and a single guarded reply. Keep raw tool data in the checkpoint.
CREATE TABLE IF NOT EXISTS marie_runtime.agent_message (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id uuid NOT NULL REFERENCES marie_runtime.agent_thread(id) ON DELETE CASCADE,
    role text NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content text,
    turn_id uuid,
    job_id uuid,
    run_attempt_id uuid,
    tool_call_id varchar(256),
    tool_name varchar(128),
    tool_success boolean,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK ((role = 'user') = (turn_id IS NULL)),
    CHECK ((role = 'user') = (job_id IS NULL)),
    CHECK ((role = 'user') = (run_attempt_id IS NULL)),
    CHECK ((role = 'tool') = (content IS NULL)),
    CHECK ((role = 'tool') = (tool_call_id IS NOT NULL)),
    CHECK ((role = 'tool') = (tool_name IS NOT NULL)),
    CHECK ((role = 'tool') = (tool_success IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS agent_message_thread_idx
    ON marie_runtime.agent_message(thread_id, created_at DESC, id DESC);
CREATE UNIQUE INDEX IF NOT EXISTS agent_message_reply_idx
    ON marie_runtime.agent_message(turn_id) WHERE role='assistant';
CREATE UNIQUE INDEX IF NOT EXISTS agent_message_tool_idx
    ON marie_runtime.agent_message(turn_id, tool_call_id) WHERE role='tool';
