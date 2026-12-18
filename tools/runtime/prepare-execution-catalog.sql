-- Run only inside the revision 139 upgrade transaction. See config/psql/schema/README.md.
DO $upgrade$
DECLARE
    target text;
    populated boolean;
BEGIN
    IF NOT EXISTS (
        SELECT FROM information_schema.view_table_usage
        WHERE view_schema='marie_runtime' AND view_name='organization_extension_tools'
          AND table_schema='marie_studio' AND table_name='extension_installs'
    ) THEN
        RAISE EXCEPTION 'Expected the original Studio-backed organization_extension_tools view. Check the database and revision before running this one-time upgrade.';
    END IF;

    -- The Studio publisher rebuilds all nine destinations. Never replace existing records.
    FOREACH target IN ARRAY ARRAY['agent_execution','agent_model_choices','agent_session_pins',
        'agent_tool_grants','query_plan_routes','datasource_grants',
        'plugin_credential_slots','plugin_credential_grants'] LOOP
        IF to_regclass('marie_runtime.' || target) IS NOT NULL THEN
            EXECUTE format('LOCK TABLE marie_runtime.%I IN ACCESS EXCLUSIVE MODE', target);
            EXECUTE format('SELECT EXISTS (SELECT FROM marie_runtime.%I)', target) INTO populated;
            IF populated THEN
                RAISE EXCEPTION 'Refusing to overwrite populated marie_runtime.%', target;
            END IF;
        END IF;
    END LOOP;

    -- Revision 140 changes view column types and the tool function's result shape.
    FOR target IN
        SELECT DISTINCT view_name FROM information_schema.view_table_usage
        WHERE view_schema='marie_runtime' AND table_schema='marie_studio'
          AND view_name IN ('organization_extension_tools','agent_model_default',
                            'agent_model_overrides','agent_package_access','agent_package_sessions')
    LOOP
        EXECUTE format('DROP VIEW marie_runtime.%I RESTRICT', target);
    END LOOP;
    IF EXISTS (
        SELECT FROM pg_proc
        WHERE oid=to_regprocedure('marie_runtime.agent_package_tool_catalog(uuid,uuid,uuid[],text)')
          AND proargnames[5:10]=ARRAY['tool_id','name','slug','description','binding','category']
    ) THEN
        DROP FUNCTION marie_runtime.agent_package_tool_catalog(uuid,uuid,uuid[],text) RESTRICT;
    END IF;
END;
$upgrade$;
