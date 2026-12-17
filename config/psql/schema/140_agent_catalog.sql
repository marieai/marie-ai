CREATE OR REPLACE VIEW marie_runtime.agent_model_default WITH (security_invoker = true) AS
SELECT model FROM marie_runtime.agent_model_choices
ORDER BY (preference='feature_chat_assistant') DESC LIMIT 1;

CREATE OR REPLACE VIEW marie_runtime.agent_model_overrides WITH (security_invoker = true) AS
SELECT id, model, visibility, organization_id, created_by_id
FROM marie_runtime.agent_execution OFFSET 0;

CREATE OR REPLACE VIEW marie_runtime.agent_package_access WITH (security_invoker = true) AS
SELECT id, organization_id, created_by_id, visibility, package_digest
FROM marie_runtime.agent_execution
WHERE organization_id IS NOT NULL AND package_digest IS NOT NULL OFFSET 0;

CREATE OR REPLACE VIEW marie_runtime.agent_package_sessions WITH (security_invoker = true) AS
SELECT thread_id, organization_id, agent_id, manifest_digest, runtime_group_id
FROM marie_runtime.agent_session_pins OFFSET 0;

-- The deployment defaults to 60 seconds. Never advertise more than the
-- sandbox's maximum attempt duration, even if fabric metadata is incorrect.
CREATE OR REPLACE FUNCTION marie_runtime.agent_composition_timeout(fabric text)
RETURNS integer LANGUAGE sql VOLATILE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp AS $$
    SELECT CASE
        WHEN metadata->'agentAttemptSeconds' IS NULL THEN 60
        WHEN jsonb_typeof(metadata->'agentAttemptSeconds') = 'number'
             AND metadata->>'agentAttemptSeconds' ~ '^[1-9][0-9]{0,2}$'
        THEN least(300, (metadata->>'agentAttemptSeconds')::integer)
        ELSE 0
    END
    FROM marie_runtime.fabric_groups
    WHERE group_id = fabric AND is_enabled FOR SHARE;
$$;

-- Expose just the agent catalog from operator-owned fabric metadata. The row lock
-- serializes Save and runtime admission with a concurrent capability withdrawal.
CREATE OR REPLACE FUNCTION marie_runtime.agent_package_model_profile(fabric text)
RETURNS TABLE(profile jsonb) LANGUAGE sql VOLATILE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp AS $$
    SELECT metadata->'agentModels' FROM marie_runtime.fabric_groups
    WHERE group_id = fabric AND is_enabled FOR SHARE;
$$;

CREATE OR REPLACE FUNCTION marie_runtime.agent_package_model_allowed(
    fabric text, model text, settings jsonb, output_kind text
) RETURNS boolean LANGUAGE plpgsql VOLATILE
SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    catalog jsonb;
    candidate jsonb;
    selected jsonb;
    ids text[] := '{}';
    tuning text;
BEGIN
    IF model IS NULL OR btrim(model) = '' OR output_kind IS NULL OR output_kind NOT IN ('text','schema')
       OR jsonb_typeof(settings) IS DISTINCT FROM 'object' THEN RETURN false; END IF;
    IF settings - ARRAY['temperature','reasoningEffort','verbosity'] <> '{}'::jsonb THEN RETURN false; END IF;
    IF settings ? 'temperature' THEN
        IF jsonb_typeof(settings->'temperature') <> 'number' THEN RETURN false; END IF;
        IF (settings->>'temperature')::numeric NOT BETWEEN 0 AND 2 THEN RETURN false; END IF;
    END IF;
    SELECT profile INTO catalog FROM marie_runtime.agent_package_model_profile(fabric);
    IF NOT FOUND THEN RETURN false; END IF;
    IF catalog IS NULL THEN
        RETURN output_kind = 'text' AND settings - 'temperature' = '{}'::jsonb;
    END IF;
    IF jsonb_typeof(catalog) IS DISTINCT FROM 'object' OR jsonb_typeof(catalog->'models') IS DISTINCT FROM 'array'
       OR jsonb_typeof(catalog->'defaultModelId') IS DISTINCT FROM 'string'
       OR catalog - ARRAY['models','defaultModelId'] <> '{}'::jsonb THEN RETURN false; END IF;
    FOR candidate IN SELECT value FROM jsonb_array_elements(catalog->'models') LOOP
        IF jsonb_typeof(candidate) IS DISTINCT FROM 'object' OR jsonb_typeof(candidate->'id') IS DISTINCT FROM 'string'
           OR length(btrim(candidate->>'id')) = 0 OR length(candidate->>'id') > 255
           OR btrim(candidate->>'id') <> candidate->>'id' OR candidate->>'id' = ANY(ids)
           OR candidate - ARRAY['id','temperature','structuredOutput','reasoningEffort','verbosity'] <> '{}'::jsonb
           THEN RETURN false; END IF;
        ids := array_append(ids, candidate->>'id');
        IF candidate ? 'temperature' AND jsonb_typeof(candidate->'temperature') <> 'boolean'
           OR candidate ? 'structuredOutput' AND jsonb_typeof(candidate->'structuredOutput') <> 'boolean'
           THEN RETURN false; END IF;
        FOREACH tuning IN ARRAY ARRAY['reasoningEffort','verbosity'] LOOP
            IF candidate ? tuning AND (jsonb_typeof(candidate->tuning) <> 'array'
               OR NOT ('["low","medium","high"]'::jsonb @> (candidate->tuning))) THEN RETURN false; END IF;
        END LOOP;
        IF candidate->>'id' = model THEN selected := candidate; END IF;
    END LOOP;
    IF NOT (catalog->>'defaultModelId' = ANY(ids)) OR selected IS NULL THEN RETURN false; END IF;
    IF output_kind = 'schema' AND selected->'structuredOutput' IS DISTINCT FROM 'true'::jsonb
       OR settings ? 'temperature' AND selected->'temperature' IS DISTINCT FROM 'true'::jsonb
       THEN RETURN false; END IF;
    FOREACH tuning IN ARRAY ARRAY['reasoningEffort','verbosity'] LOOP
        IF settings ? tuning AND (jsonb_typeof(settings->tuning) <> 'string'
           OR NOT coalesce((selected->tuning) ? (settings->>tuning), false)) THEN RETURN false; END IF;
    END LOOP;
    RETURN true;
END;
$$;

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
               (t.binding IN ('file_read','file_write','file_edit','shell')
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

-- The current saved policy is an additional ceiling for already admitted runs.
CREATE OR REPLACE FUNCTION marie_runtime.agent_package_tool_allowed(org uuid,agent uuid,tool uuid,from_step boolean,fabric text DEFAULT NULL)
RETURNS text LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path=pg_catalog,pg_temp AS $$
DECLARE
    grants jsonb;
    step_allowed boolean;
    owner_id uuid;
    assigned jsonb;
BEGIN
    SELECT tools, allow_step_tools, CASE WHEN visibility='personal' THEN created_by_id END
    INTO grants, step_allowed, owner_id FROM marie_runtime.agent_execution
    WHERE id=agent AND organization_id=org AND package_digest IS NOT NULL FOR SHARE;
    IF NOT FOUND OR jsonb_typeof(grants) IS DISTINCT FROM 'array' OR from_step IS NULL THEN RETURN NULL; END IF;
    SELECT entry INTO assigned FROM jsonb_array_elements(grants) entry WHERE entry->>'toolId'=tool::text;
    IF from_step THEN
        IF NOT step_allowed OR assigned IS NOT NULL THEN RETURN NULL; END IF;
    ELSIF (assigned->'enabled') IS DISTINCT FROM 'true'::jsonb THEN
        RETURN NULL;
    END IF;
    RETURN (SELECT c.binding FROM marie_runtime.agent_package_tool_catalog(org,owner_id,ARRAY[tool],fabric) c);
END
$$;

REVOKE ALL ON FUNCTION marie_runtime.agent_package_tool_allowed(uuid,uuid,uuid,boolean,text) FROM PUBLIC;
