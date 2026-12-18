-- Studio publishes active organization and workspace pairs. Only the runtime reads MCP registrations.
CREATE TABLE IF NOT EXISTS marie_runtime.agent_mcp_workspaces (
    workspace_id uuid PRIMARY KEY,
    organization_id uuid NOT NULL
);
REVOKE ALL ON marie_runtime.agent_mcp_workspaces FROM PUBLIC;

-- Operators can publish a specific credential-free tool for organization agents.
-- Bind to the approved destination and schema, never to the entire workspace.
CREATE TABLE IF NOT EXISTS marie_runtime.agent_mcp_public_tools (
    organization_id uuid NOT NULL,
    tool_id uuid NOT NULL,
    workspace_id uuid NOT NULL,
    PRIMARY KEY (organization_id, tool_id)
);
REVOKE ALL ON marie_runtime.agent_mcp_public_tools FROM PUBLIC;

-- Operators inspect a specific workspace. A NULL workspace returns only
-- approved credential-free tools for organization agents.
CREATE OR REPLACE FUNCTION marie_runtime.agent_mcp_workspace_tools(
    org uuid, workspace uuid, selected uuid[] DEFAULT NULL
) RETURNS TABLE (
    tool_id uuid, server_id uuid, workspace_id uuid, server_name text,
    slug text, binding text, description text, input_schema jsonb
) LANGUAGE sql VOLATILE SECURITY INVOKER SET search_path=pg_catalog,pg_temp AS $$
    SELECT ident.id, s.id, w.workspace_id, s.name::text, t->>'slug', t->>'name',
           coalesce(nullif(t->>'description',''), t->>'name'), t->'input_schema'
    FROM marie_runtime.agent_mcp_workspaces w
    JOIN {schema}.mcp_server_registrations s ON s.workspace_id=w.workspace_id::text
    CROSS JOIN LATERAL jsonb_array_elements(s.discovered_tools) t
    CROSS JOIN LATERAL (
        SELECT encode(sha256(convert_to(jsonb_build_array(
            org,w.workspace_id,s.id,s.url,t->>'name',t->'input_schema'
        )::text,'UTF8')), 'hex') AS hash
    ) seed
    CROSS JOIN LATERAL (
        SELECT (substr(hash,1,12) || '8' || substr(hash,14,3) || '8' || substr(hash,18,15))::uuid AS id
    ) ident
    WHERE w.organization_id=org AND (
        w.workspace_id=workspace
        OR (workspace IS NULL AND s.auth_type='none' AND s.headers='{}'::jsonb AND EXISTS (
            SELECT FROM marie_runtime.agent_mcp_public_tools p
            WHERE p.organization_id=org AND p.tool_id=ident.id AND p.workspace_id=w.workspace_id
            FOR SHARE OF p
        ))
    )
      AND s.is_enabled AND s.status='active' AND s.transport='streamable_http'
      AND t->>'name' ~ '^[a-zA-Z_][a-zA-Z_0-9]*$' AND length(t->>'name') <= 64
      AND t->>'name' NOT IN ('handoff_to_agent','file_read','file_write','file_edit','shell')
      AND t->'input_schema'->>'type'='object' AND length(coalesce(t->>'description','')) <= 4096
      AND (selected IS NULL OR ident.id=ANY(selected))
    ORDER BY ident.id
    FOR SHARE OF s,w
$$;

REVOKE ALL ON FUNCTION marie_runtime.agent_mcp_workspace_tools(uuid,uuid,uuid[]) FROM PUBLIC;

-- Resolve the active workspace for a personal agent. Missing membership or
-- workspace must never fall back to the organization catalog.
CREATE OR REPLACE FUNCTION marie_runtime.agent_mcp_tool_catalog(
    org uuid, agent_owner uuid, selected uuid[] DEFAULT NULL
) RETURNS TABLE (
    tool_id uuid, server_id uuid, workspace_id uuid, server_name text,
    slug text, binding text, description text, input_schema jsonb
) LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path=pg_catalog,pg_temp AS $$
DECLARE
    workspace uuid;
BEGIN
    IF agent_owner IS NOT NULL THEN
        SELECT u.active_workspace_id INTO workspace
        FROM marie_runtime."user" u
        JOIN marie_runtime.organization_membership m
          ON m.user_id=u.id AND m.organization_id=org AND m.status='active'
        WHERE u.id=agent_owner AND u.is_active AND u.active_organization_id=org
        FOR SHARE OF u,m;
        IF workspace IS NULL THEN RETURN; END IF;
    END IF;
    RETURN QUERY SELECT * FROM marie_runtime.agent_mcp_workspace_tools(org,workspace,selected);
END;
$$;
REVOKE ALL ON FUNCTION marie_runtime.agent_mcp_tool_catalog(uuid,uuid,uuid[]) FROM PUBLIC;

-- Only explicitly assigned tools are eligible. Workflow step additions cannot
-- inherit access to a personal workspace.
CREATE OR REPLACE FUNCTION marie_runtime.agent_mcp_tool_allowed(org uuid, agent uuid, tool uuid)
RETURNS jsonb LANGUAGE sql VOLATILE SECURITY DEFINER SET search_path=pg_catalog,pg_temp AS $$
    SELECT jsonb_build_object('serverId',c.server_id,'workspaceId',c.workspace_id,
                             'name',c.binding,'description',c.description,'inputSchema',c.input_schema)
    FROM marie_runtime.agent_execution a
    CROSS JOIN LATERAL marie_runtime.agent_mcp_tool_catalog(
        org,CASE WHEN a.visibility='personal' THEN a.created_by_id END,ARRAY[tool]) c
    WHERE a.id=agent AND a.organization_id=org AND a.visibility IN ('personal','organization')
      AND (a.visibility='organization' OR a.created_by_id IS NOT NULL)
      AND a.package_digest IS NOT NULL
      AND a.tools @> jsonb_build_array(jsonb_build_object('toolId',tool,'enabled',true))
    FOR SHARE OF a
$$;
REVOKE ALL ON FUNCTION marie_runtime.agent_mcp_tool_allowed(uuid,uuid,uuid) FROM PUBLIC;
