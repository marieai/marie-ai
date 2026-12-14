-- Bind a saved Studio agent to the conversation. Its model is resolved for each turn.
ALTER TABLE marie_runtime.agent_thread ADD COLUMN IF NOT EXISTS assistant_id uuid;
