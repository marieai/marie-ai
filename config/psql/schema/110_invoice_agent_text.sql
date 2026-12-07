-- Free-form guest output belongs to the scoped workflow, outside job history.
ALTER TABLE {schema}.invoice_workflow
    ADD COLUMN IF NOT EXISTS agent_text text CHECK (octet_length(agent_text) <= 8192);
