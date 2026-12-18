-- The scheduler replays 143 before this upgrade. Preserve workspace mappings
-- and existing tool approvals while removing the obsolete ownership fields.
ALTER TABLE IF EXISTS marie_runtime.agent_mcp_workspaces DROP COLUMN IF EXISTS personal_owner;
ALTER TABLE marie_runtime.agent_mcp_public_tools DROP COLUMN IF EXISTS workspace_owner;
