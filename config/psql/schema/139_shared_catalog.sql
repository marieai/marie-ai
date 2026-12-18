-- Only execution records are published here. Empty catalogs grant no access.
-- IF NOT EXISTS also skips a view with the same name. Stop before partial DDL.
DO $catalog$
BEGIN
    IF EXISTS (
        SELECT FROM pg_class
        WHERE oid = to_regclass('marie_runtime.organization_extension_tools')
          AND relkind = 'v'
    ) THEN
        RAISE EXCEPTION 'marie_runtime.organization_extension_tools is still a view. Revision 139 requires a table.'
            USING HINT = 'Follow the revision 139 upgrade in config/psql/schema/README.md before restarting the gateway.';
    END IF;
END;
$catalog$;

CREATE TABLE IF NOT EXISTS marie_runtime.agent_execution (
    id uuid PRIMARY KEY,
    organization_id uuid,
    created_by_id uuid,
    visibility text NOT NULL,
    model text,
    package_digest text,
    tools jsonb,
    allow_step_tools boolean NOT NULL
);

CREATE TABLE IF NOT EXISTS marie_runtime.agent_model_choices (
    id uuid PRIMARY KEY,
    preference text NOT NULL UNIQUE CHECK (preference IN ('feature_chat_assistant','default_config')),
    model text NOT NULL
);

CREATE TABLE IF NOT EXISTS marie_runtime.agent_session_pins (
    thread_id uuid PRIMARY KEY,
    organization_id uuid NOT NULL,
    agent_id uuid NOT NULL,
    manifest_digest text NOT NULL,
    runtime_group_id text NOT NULL
);

CREATE TABLE IF NOT EXISTS marie_runtime.agent_tool_grants (
    tool_id uuid PRIMARY KEY,
    organization_id uuid,
    created_by_id uuid,
    visibility text NOT NULL,
    binding text NOT NULL CHECK (binding IN ('get_node_defaults','get_node_types','file_read','file_write','file_edit','shell'))
);
REVOKE ALL ON marie_runtime.agent_tool_grants FROM PUBLIC;

CREATE TABLE IF NOT EXISTS marie_runtime.query_plan_routes (
    id uuid PRIMARY KEY,
    workspace_id uuid NOT NULL,
    organization_id uuid NOT NULL,
    name text NOT NULL,
    published_to_groups text[]
);
CREATE INDEX IF NOT EXISTS query_plan_routes_workspace_idx ON marie_runtime.query_plan_routes(workspace_id);

-- Active, trusted actions only. Credentials carry references, never secret values.
CREATE TABLE IF NOT EXISTS marie_runtime.organization_extension_tools (
    organization_id uuid NOT NULL,
    install_id uuid NOT NULL,
    package_id uuid NOT NULL,
    package_ref text NOT NULL,
    source_digest text NOT NULL,
    trust_level text NOT NULL,
    provider_id uuid NOT NULL,
    provider_ref text NOT NULL,
    tool_ref text NOT NULL,
    PRIMARY KEY (install_id, provider_id, tool_ref)
);
CREATE INDEX IF NOT EXISTS organization_extension_tools_package_idx ON marie_runtime.organization_extension_tools(package_id);

CREATE TABLE IF NOT EXISTS marie_runtime.datasource_grants (
    organization_id uuid NOT NULL,
    workspace_id uuid,
    install_id uuid NOT NULL,
    package_id uuid NOT NULL,
    package_ref text NOT NULL,
    source_digest text NOT NULL,
    trust_level text NOT NULL,
    provider_id uuid,
    datasource_ref text NOT NULL,
    output_schema jsonb,
    runtime_policy jsonb,
    PRIMARY KEY (install_id, datasource_ref)
);
CREATE INDEX IF NOT EXISTS datasource_grants_package_idx ON marie_runtime.datasource_grants(package_id);

CREATE TABLE IF NOT EXISTS marie_runtime.plugin_credential_slots (
    id uuid PRIMARY KEY,
    provider_id uuid NOT NULL,
    name text NOT NULL,
    required boolean NOT NULL
);
CREATE INDEX IF NOT EXISTS plugin_credential_slots_provider_idx ON marie_runtime.plugin_credential_slots(provider_id);

CREATE TABLE IF NOT EXISTS marie_runtime.plugin_credential_grants (
    id uuid PRIMARY KEY,
    requirement_id uuid NOT NULL,
    organization_id uuid NOT NULL,
    install_id uuid,
    workspace_id uuid,
    owner_type text NOT NULL,
    owner_id uuid,
    secret_ref text NOT NULL
);
CREATE INDEX IF NOT EXISTS plugin_credential_grants_install_idx ON marie_runtime.plugin_credential_grants(install_id, requirement_id);
