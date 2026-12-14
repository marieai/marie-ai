-- The prototype used separate route, release, quota and result records.
-- Keep its history intact. Never strand a guest during an upgrade.
DO $$
BEGIN
    IF to_regclass('{schema}.sandbox_route') IS NOT NULL THEN
        IF EXISTS (SELECT FROM {schema}.sandbox_route WHERE accepting)
           OR EXISTS (SELECT FROM {schema}.sandbox_allocation WHERE cleanup='pending')
           OR EXISTS (SELECT FROM {schema}.job j JOIN {schema}.sandbox_input i ON i.job_id=j.id
                      WHERE j.state::text IN ('created','active','retry','suspended')) THEN
            RAISE EXCEPTION 'Drain sandbox routes and settle outstanding jobs and resources before upgrading';
        END IF;
    END IF;
    IF to_regclass('{schema}.sandbox_effect') IS NOT NULL THEN
        IF EXISTS (SELECT FROM {schema}.sandbox_effect WHERE state <> 'confirmed') THEN
            RAISE EXCEPTION 'Reconcile outstanding sandbox writes before upgrading';
        END IF;
    END IF;
END $$;
DROP TRIGGER IF EXISTS sandbox_activation ON {schema}.job_attempt;

-- Private admission and publication state. Job data and output stay in their normal columns.
ALTER TABLE {schema}.job ADD COLUMN IF NOT EXISTS organization_id uuid;
DO $$
BEGIN
    IF EXISTS (SELECT FROM information_schema.columns WHERE table_schema='{schema}'
               AND table_name='job' AND column_name='execution') THEN
        IF EXISTS (SELECT FROM {schema}.job WHERE execution IS NOT NULL AND organization_id IS NOT NULL
                   AND organization_id IS DISTINCT FROM (execution->>'organization_id')::uuid) THEN
            RAISE EXCEPTION 'Conflicting organization on legacy sandbox job';
        END IF;
        ALTER TABLE {schema}.job RENAME COLUMN execution TO sandbox;
        UPDATE {schema}.job SET organization_id=(sandbox->>'organization_id')::uuid,
               sandbox=sandbox-'organization_id' WHERE sandbox IS NOT NULL;
        IF EXISTS (SELECT FROM {schema}.job WHERE sandbox IS NOT NULL AND organization_id IS NULL) THEN
            RAISE EXCEPTION 'Missing organization on legacy sandbox job';
        END IF;
    END IF;
END $$;
ALTER TABLE {schema}.job ADD COLUMN IF NOT EXISTS sandbox jsonb;

-- Cleanup must survive job and job_attempt retention. No cascading foreign keys.
CREATE TABLE IF NOT EXISTS {schema}.execution_resource (
    run_attempt_id uuid PRIMARY KEY,
    job_id uuid NOT NULL,
    claim jsonb NOT NULL,
    binding jsonb NOT NULL,
    provider_data jsonb NOT NULL DEFAULT '{}',
    phase text NOT NULL DEFAULT 'intent' CHECK (phase IN ('intent','launching','ready','running','terminal')),
    version bigint NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    deadline timestamptz NOT NULL,
    settlement_bound timestamptz NOT NULL,
    plugin_disposition text CHECK (plugin_disposition IN ('not_extractable','ocr_requested')),
    cleanup text NOT NULL DEFAULT 'pending' CHECK (cleanup IN ('pending','confirmed')),
    cleanup_owner uuid,
    cleanup_until timestamptz,
    cleanup_failures integer NOT NULL DEFAULT 0,
    first_failure timestamptz,
    next_retry timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS resource_cleanup_due ON {schema}.execution_resource(next_retry) WHERE cleanup='pending';

-- Install retention together with the columns and table it references.
CREATE OR REPLACE FUNCTION {schema}.purge_dags_older_than(
    p_older_than_hours INTEGER,
    p_planner_name TEXT DEFAULT NULL
)
RETURNS TABLE (
    dags_deleted BIGINT,
    jobs_deleted BIGINT
)
LANGUAGE plpgsql
AS $function$
DECLARE
    v_cutoff TIMESTAMPTZ;
    v_planner_name TEXT := NULLIF(BTRIM(p_planner_name), '');
    v_previous_event_setting TEXT := current_setting(
        '{schema}.suppress_dag_delete_events',
        TRUE
    );
BEGIN
    IF p_older_than_hours IS NULL OR p_older_than_hours <= 0 THEN
        RAISE EXCEPTION 'p_older_than_hours must be greater than zero'
            USING ERRCODE = '22023';
    END IF;

    v_cutoff := NOW() - make_interval(hours => p_older_than_hours);
    PERFORM set_config(
        '{schema}.suppress_dag_delete_events',
        'on',
        TRUE
    );

    RETURN QUERY
    WITH candidates AS MATERIALIZED (
        SELECT d.id
        FROM {schema}.dag AS d
        WHERE d.state IN ('completed', 'failed', 'cancelled', 'expired')
          AND d.completed_on IS NOT NULL
          AND d.completed_on < v_cutoff
          AND (v_planner_name IS NULL OR d.planner = v_planner_name)
          AND NOT EXISTS (
              SELECT 1
              FROM {schema}.job AS j
              WHERE j.dag_id = d.id
                AND (j.sandbox->>'materialization' = 'reserved' OR j.state::TEXT NOT IN (
                    'completed',
                    'skipped',
                    'expired',
                    'cancelled',
                    'failed'
                ))
          )
        FOR UPDATE OF d SKIP LOCKED
    ), job_count AS MATERIALIZED (
        SELECT COUNT(*)::BIGINT AS value
        FROM {schema}.job AS j
        JOIN candidates AS c ON c.id = j.dag_id
    ), deleted_attempts AS (
        DELETE FROM {schema}.job_attempt AS ja
        USING candidates AS c
        WHERE ja.dag_id = c.id
        RETURNING ja.run_attempt_id
    ), deleted AS (
        DELETE FROM {schema}.dag AS d
        USING candidates AS c
        WHERE d.id = c.id
        RETURNING d.id
    )
    SELECT
        (SELECT COUNT(*)::BIGINT FROM deleted),
        (SELECT value FROM job_count);

    -- An unconfirmed VM can outlive both the job and its attempt history.
    DELETE FROM {schema}.execution_resource AS r
    WHERE r.cleanup = 'confirmed'
      AND NOT EXISTS (SELECT FROM {schema}.job AS j WHERE j.id = r.job_id);

    PERFORM set_config(
        '{schema}.suppress_dag_delete_events',
        COALESCE(v_previous_event_setting, ''),
        TRUE
    );
END;
$function$;

COMMENT ON FUNCTION {schema}.purge_dags_older_than(INTEGER, TEXT) IS
    'Deletes terminal DAGs completed more than the requested hours ago, '
    'including their live jobs and job attempts, optionally for one planner. '
    'Existing DAG and job history is retained; delete events are skipped.';
