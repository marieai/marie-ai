-- Only authorized session tools may run isolated Python or publish files.
ALTER TABLE marie_runtime.agent_tool_grants
    DROP CONSTRAINT IF EXISTS agent_tool_grants_binding_check,
    DROP CONSTRAINT IF EXISTS agent_tool_grants_web_binding_check,
    DROP CONSTRAINT IF EXISTS agent_tool_grants_system_binding_check,
    ADD CONSTRAINT agent_tool_grants_system_binding_check CHECK (
        binding IN ('get_node_defaults','get_node_types','file_read','file_write','file_edit','shell','web_search','web_fetch','execute_python','publish_artifact')
    );

-- The optional ID filter locks only the selected catalog rows during Save or dispatch.
CREATE OR REPLACE FUNCTION marie_runtime.agent_package_tool_catalog(org uuid, agent_owner uuid, selected uuid[] DEFAULT NULL, fabric text DEFAULT NULL)
RETURNS TABLE(tool_id uuid,binding text)
LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path=pg_catalog,pg_temp AS $$
DECLARE
    capabilities jsonb;
BEGIN
    IF fabric IS NOT NULL THEN
        EXECUTE $profile$
            SELECT metadata->'agentSystemTools' FROM marie_runtime.fabric_groups
            WHERE group_id=$1 AND is_enabled
        $profile$ || CASE WHEN selected IS NULL THEN '' ELSE ' FOR SHARE' END
        INTO capabilities USING fabric;
    END IF;
    -- A palette read needs a snapshot. Save and dispatch hold their selected rows through commit.
    RETURN QUERY EXECUTE $catalog$
        SELECT t.tool_id,t.binding
        FROM marie_runtime.agent_tool_grants t
        WHERE ($3 IS NULL OR t.tool_id=ANY($3))
          AND (t.binding IN ('get_node_defaults','get_node_types') OR
               (t.binding IN ('file_read','file_write','file_edit','shell','web_search','web_fetch','execute_python','publish_artifact')
                AND jsonb_typeof($4)='array' AND $4 ? t.binding))
          AND ((t.visibility='system' AND t.organization_id IS NULL)
            OR (t.organization_id=$1 AND (t.visibility='organization' OR (t.visibility='personal' AND t.created_by_id=$2))))
        ORDER BY t.tool_id
    $catalog$ || CASE WHEN selected IS NULL THEN '' ELSE ' FOR SHARE OF t' END
    USING org, agent_owner, selected, capabilities;
END
$$;

-- Grant EXECUTE separately to Studio when using a separate login.
-- Workers only need the policy check below.
REVOKE ALL ON FUNCTION marie_runtime.agent_package_tool_catalog(uuid,uuid,uuid[],text) FROM PUBLIC;
