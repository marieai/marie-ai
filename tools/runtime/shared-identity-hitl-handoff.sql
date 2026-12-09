-- Run on an existing installation with writers stopped, before the new bootstrap.
-- SET SCHEMA keeps row IDs, sequences, grants and incoming foreign keys intact.
BEGIN;
SELECT pg_advisory_xact_lock(hashtext('marie_runtime.shared_identity_hitl_handoff'));
CREATE SCHEMA IF NOT EXISTS marie_runtime;

DO $$
DECLARE
    shared_tables constant text[] := ARRAY[
        'role', 'scope', 'role_scope', 'user', 'organization_membership', 'api_key', 'external_identity_link',
        'hitl_request', 'hitl_response', 'hitl_notification', 'hitl_metrics'
    ];
    shared_enums constant text[] := ARRAY[
        'organization_membership_role', 'organization_membership_status',
        'hitl_request_type', 'hitl_request_status', 'hitl_priority'
    ];
    name text;
    has_rows boolean;
    private_dependency text;
BEGIN
    -- The old scheduler bootstrap created a second, incompatible set of HITL tables.
    FOREACH name IN ARRAY ARRAY['hitl_request', 'hitl_response', 'hitl_notification', 'hitl_metrics'] LOOP
        IF to_regclass(format('marie_scheduler.%I', name)) IS NOT NULL THEN
            EXECUTE format('LOCK TABLE marie_scheduler.%I IN ACCESS EXCLUSIVE MODE', name);
            EXECUTE format('SELECT EXISTS (SELECT FROM marie_scheduler.%I)', name) INTO has_rows;
            IF has_rows THEN
                RAISE EXCEPTION 'Legacy marie_scheduler.% contains records. Reconcile its older record format before transferring shared HITL ownership.', name;
            END IF;
        END IF;
    END LOOP;
    DROP TABLE IF EXISTS marie_scheduler.hitl_response, marie_scheduler.hitl_notification,
                         marie_scheduler.hitl_metrics, marie_scheduler.hitl_request;
    DROP FUNCTION IF EXISTS marie_scheduler.update_hitl_request_updated_at();
    DROP FUNCTION IF EXISTS marie_scheduler.install_event_review_completion();
    DROP TYPE IF EXISTS marie_scheduler.hitl_request_type, marie_scheduler.hitl_request_status, marie_scheduler.hitl_priority;

    FOREACH name IN ARRAY shared_enums LOOP
        IF to_regtype(format('marie_studio.%I', name)) IS NOT NULL THEN
            EXECUTE format('ALTER TYPE marie_studio.%I SET SCHEMA marie_runtime', name);
        END IF;
    END LOOP;
    FOREACH name IN ARRAY shared_tables LOOP
        IF to_regclass(format('marie_studio.%I', name)) IS NOT NULL THEN
            IF to_regclass(format('marie_runtime.%I', name)) IS NOT NULL THEN
                RAISE EXCEPTION 'Both schemas own %. Run the handoff before bootstrapping the new runtime tables.', name;
            END IF;
            EXECUTE format('ALTER TABLE marie_studio.%I SET SCHEMA marie_runtime', name);
        END IF;
    END LOOP;

    -- Legacy Studio releases attached their own timestamp triggers to these two tables.
    -- The runtime bootstrap installs the same behavior with its own functions.
    FOR name IN
        SELECT c.relname FROM pg_trigger t
        JOIN pg_class c ON c.oid=t.tgrelid
        JOIN pg_proc p ON p.oid=t.tgfoid
        WHERE c.relnamespace='marie_runtime'::regnamespace AND p.pronamespace=to_regnamespace('marie_studio')
          AND (c.relname,t.tgname) IN (('user','update_user_updated_at'),('role','update_role_updated_at'))
    LOOP
        EXECUTE format('DROP TRIGGER %I ON marie_runtime.%I', 'update_' || name || '_updated_at', name);
    END LOOP;

    SELECT format('%I.%I', c.relname, con.conname) INTO private_dependency
    FROM pg_constraint con JOIN pg_class c ON c.oid=con.conrelid JOIN pg_class target ON target.oid=con.confrelid
    WHERE c.relnamespace='marie_runtime'::regnamespace AND c.relname=ANY(shared_tables)
      AND target.relnamespace=to_regnamespace('marie_studio') LIMIT 1;
    IF FOUND THEN
        RAISE EXCEPTION 'Shared table still references a private Studio table through %. Resolve the dependency before transferring ownership.', private_dependency;
    END IF;
    SELECT format('%I.%I', c.relname, t.tgname) INTO private_dependency
    FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid JOIN pg_proc p ON p.oid=t.tgfoid
    WHERE c.relnamespace='marie_runtime'::regnamespace AND c.relname=ANY(shared_tables)
      AND p.pronamespace=to_regnamespace('marie_studio') LIMIT 1;
    IF FOUND THEN
        RAISE EXCEPTION 'Shared table still runs a private Studio trigger %. Resolve the dependency before transferring ownership.', private_dependency;
    END IF;
END $$;
COMMIT;
