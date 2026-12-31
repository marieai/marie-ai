-- Outputs share the lifetime and ownership of the guarded assistant reply.
CREATE TABLE IF NOT EXISTS marie_runtime.agent_artifact (
    id uuid PRIMARY KEY,
    reply_id uuid NOT NULL REFERENCES marie_runtime.agent_message(id) ON DELETE CASCADE,
    name text NOT NULL CHECK (name ~ '^[A-Za-z0-9][A-Za-z0-9._-]{0,126}$'),
    digest text NOT NULL CHECK (digest ~ '^[0-9a-f]{64}$'),
    content bytea NOT NULL CHECK (octet_length(content) BETWEEN 1 AND 4194304)
);
CREATE INDEX IF NOT EXISTS agent_artifact_reply_idx ON marie_runtime.agent_artifact(reply_id);
REVOKE ALL ON marie_runtime.agent_artifact FROM PUBLIC;
