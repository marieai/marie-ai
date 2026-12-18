-- Optional, worker-only history. The thread still owns its current snapshot.
CREATE TABLE IF NOT EXISTS marie_runtime.agent_checkpoint (
    thread_id uuid NOT NULL REFERENCES marie_runtime.agent_thread(id) ON DELETE CASCADE,
    turn_id uuid NOT NULL,
    sequence_id bigint GENERATED ALWAYS AS IDENTITY,
    snapshot bytea NOT NULL,
    PRIMARY KEY (thread_id, turn_id)
);

CREATE INDEX IF NOT EXISTS agent_checkpoint_history_idx
    ON marie_runtime.agent_checkpoint (thread_id, sequence_id DESC);

-- Only trusted operators with existing table privileges may rewind model context.
-- Conversation history, pending work and already executed tools are never replayed.
CREATE OR REPLACE FUNCTION marie_runtime.restore_agent_checkpoint(
    org uuid, actor uuid, thread uuid, turn uuid
) RETURNS boolean LANGUAGE sql SECURITY INVOKER AS $restore$
    WITH restored AS (
        UPDATE marie_runtime.agent_thread t
        SET agent_snapshot = c.snapshot, updated_at = clock_timestamp()
        FROM marie_runtime.agent_checkpoint c
        WHERE t.id = thread AND t.organization_id = org AND t.user_id = actor
          AND c.thread_id = t.id AND c.turn_id = turn
          AND NOT t.is_archived AND t.pending_turn_id IS NULL AND t.pending_job_id IS NULL
          AND EXISTS (
              SELECT FROM marie_runtime.organization_membership m
              WHERE m.organization_id = t.organization_id AND m.user_id = t.user_id
                AND m.status = 'active'
          )
          AND (convert_from(t.agent_snapshot, 'UTF8')::json -> 'owner')::jsonb =
              (convert_from(c.snapshot, 'UTF8')::json -> 'owner')::jsonb
        RETURNING t.id
    )
    SELECT EXISTS (SELECT FROM restored)
$restore$;

REVOKE ALL ON FUNCTION marie_runtime.restore_agent_checkpoint(uuid,uuid,uuid,uuid) FROM PUBLIC;
