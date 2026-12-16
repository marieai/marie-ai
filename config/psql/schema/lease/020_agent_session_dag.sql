-- A settled earlier turn must never block a subsequent turn in the same session.
CREATE OR REPLACE FUNCTION {schema}.hydrate_frontier_dags()
    RETURNS TABLE
            (
                dag_id         uuid,
                serialized_dag jsonb
            )
    LANGUAGE sql
    STABLE
AS
$$
SELECT d.id AS dag_id,
       d.serialized_dag
FROM {schema}.dag d
WHERE d.state IN ('created', 'active')
  AND d.id IN (SELECT DISTINCT j.dag_id
               FROM {schema}.job j
               WHERE j.state IN ('created', 'retry'))
  AND NOT EXISTS (
      SELECT 1
      FROM {schema}.job blocker
      WHERE blocker.dag_id = d.id
        AND (d.agent_turn_job_id IS NULL OR blocker.id = d.agent_turn_job_id)
        AND blocker.state::text IN ('failed', 'expired', 'cancelled')
  )
ORDER BY d.id;
$$;

CREATE OR REPLACE FUNCTION {schema}.admission_candidate_dags(
    p_queue_names text[],
    p_limit integer,
    p_sla_interval_seconds integer,
    p_excluded_dag_ids uuid[],
    p_owner text
)
RETURNS TABLE
        (
            dag_id         uuid,
            serialized_dag jsonb
        )
LANGUAGE plpgsql
STABLE
SET jit = off
SET plan_cache_mode = force_custom_plan
AS
$$
BEGIN
    IF p_queue_names IS NULL THEN
        RETURN QUERY
    SELECT
        d.id,
        d.serialized_dag
    FROM {schema}.dag d
    WHERE d.state IN ('created', 'active')
      AND (p_owner IS NULL OR d.run_owner IS NULL OR d.run_owner = p_owner OR d.run_lease_expires_at <= statement_timestamp())
      AND NOT EXISTS (
          SELECT 1
          FROM unnest(
              COALESCE(p_excluded_dag_ids, ARRAY[]::uuid[])
          ) AS excluded(dag_id)
          WHERE excluded.dag_id = d.id
      )
      AND EXISTS (
          SELECT 1
          FROM {schema}.job ready
          WHERE ready.dag_id = d.id
            AND ready.state IN ('created', 'retry')
            AND ready.start_after <= CURRENT_TIMESTAMP
      )
      AND NOT EXISTS (
          SELECT 1
          FROM {schema}.job routing_pending
          WHERE routing_pending.dag_id = d.id
            AND routing_pending.state IN ('created', 'retry')
            AND NOT routing_pending.llm_routing_ready
      )
      AND NOT EXISTS (
          SELECT 1
          FROM {schema}.job blocker
          WHERE blocker.dag_id = d.id
            AND (d.agent_turn_job_id IS NULL OR blocker.id = d.agent_turn_job_id)
            AND blocker.state IN ('failed', 'expired', 'cancelled')
      )
    ORDER BY
        d.priority DESC,
        COALESCE(d.soft_sla, d.hard_sla) ASC NULLS LAST,
        d.created_on,
        d.id
    LIMIT GREATEST(0, p_limit);
        RETURN;
    END IF;
    IF COALESCE(array_ndims(p_queue_names), 0) <> 1
       OR cardinality(p_queue_names) = 0
       OR array_position(p_queue_names, NULL) IS NOT NULL
       OR '' = ANY(p_queue_names) THEN
        RETURN;
    END IF;
    RETURN QUERY
    SELECT
        d.id,
        d.serialized_dag
    FROM {schema}.dag d
    WHERE d.state IN ('created', 'active')
      AND (p_owner IS NULL OR d.run_owner IS NULL OR d.run_owner = p_owner OR d.run_lease_expires_at <= statement_timestamp())
      AND NOT EXISTS (
          SELECT 1
          FROM unnest(
              COALESCE(p_excluded_dag_ids, ARRAY[]::uuid[])
          ) AS excluded(dag_id)
          WHERE excluded.dag_id = d.id
      )
      AND EXISTS (
          SELECT 1
          FROM {schema}.job ready
          WHERE ready.dag_id = d.id
            AND ready.state IN ('created', 'retry')
            AND ready.start_after <= CURRENT_TIMESTAMP
      )
      AND NOT EXISTS (
          SELECT 1
          FROM {schema}.job routing_pending
          WHERE routing_pending.dag_id = d.id
            AND routing_pending.state IN ('created', 'retry')
            AND NOT routing_pending.llm_routing_ready
      )
      AND NOT EXISTS (
          SELECT 1
          FROM {schema}.job blocker
          WHERE blocker.dag_id = d.id
            AND (d.agent_turn_job_id IS NULL OR blocker.id = d.agent_turn_job_id)
            AND blocker.state IN ('failed', 'expired', 'cancelled')
      )
      AND d.submission_name = ANY(p_queue_names)
      AND NOT EXISTS (
          SELECT 1 FROM {schema}.job mismatch
          WHERE mismatch.dag_id = d.id
            AND mismatch.name IS DISTINCT FROM d.submission_name
      )
    ORDER BY
        d.priority DESC,
        COALESCE(d.soft_sla, d.hard_sla) ASC NULLS LAST,
        d.created_on,
        d.id
    LIMIT GREATEST(0, p_limit);
END;
$$;

-- Current definition. Earlier definitions remain immutable deployment history.
CREATE OR REPLACE FUNCTION {schema}.resolve_dag_state(p_dag_id UUID)
RETURNS TEXT
LANGUAGE plpgsql
AS
$$
DECLARE
    v_turn_job      UUID;
    v_any_failed    BOOLEAN;
    v_all_done      BOOLEAN;
    v_new_state     TEXT := NULL;
BEGIN
    -- A competing resolver must commit before we read the children.
    SELECT agent_turn_job_id INTO v_turn_job
    FROM {schema}.dag WHERE id = p_dag_id FOR NO KEY UPDATE;
    IF NOT FOUND THEN
        RETURN NULL;
    END IF;

    SELECT EXISTS (
        SELECT 1
        FROM {schema}.job
        WHERE dag_id = p_dag_id
          AND (v_turn_job IS NULL OR id = v_turn_job)
          AND state::text IN ('failed', 'expired', 'cancelled')
    )
    INTO v_any_failed;

    IF v_any_failed THEN
        v_new_state := 'failed';
    ELSE
        SELECT NOT EXISTS (
            SELECT 1
            FROM {schema}.job
            WHERE dag_id = p_dag_id
              AND (v_turn_job IS NULL OR id = v_turn_job)
              AND state::text NOT IN ('completed', 'skipped')
        )
        INTO v_all_done;

        IF v_all_done THEN
            v_new_state := 'completed';
        ELSIF EXISTS (SELECT FROM {schema}.job WHERE dag_id=p_dag_id AND state='suspended')
          AND NOT EXISTS (
            SELECT FROM {schema}.job j WHERE j.dag_id=p_dag_id
            AND (j.state='active' OR (j.state IN ('created','retry') AND NOT EXISTS (
                SELECT FROM {schema}.job_dependencies dep JOIN {schema}.job parent
                    ON parent.id=dep.depends_on_id AND parent.name=dep.depends_on_name
                WHERE dep.job_id=j.id AND dep.job_name=j.name
                    AND parent.state NOT IN ('completed','skipped')
            )))
          ) THEN
            v_new_state := 'suspended';
        ELSE
            v_new_state := 'active';
        END IF;
    END IF;

    UPDATE {schema}.dag
    SET
        state = v_new_state,
        run_owner = CASE WHEN v_turn_job IS NOT NULL AND v_new_state IN ('completed','failed')
                         THEN NULL ELSE run_owner END,
        run_lease_expires_at = CASE WHEN v_turn_job IS NOT NULL AND v_new_state IN ('completed','failed')
                                    THEN NULL ELSE run_lease_expires_at END,
        completed_on = CASE
            WHEN v_new_state IN ('completed', 'failed') AND completed_on IS NULL
            THEN NOW()
            ELSE completed_on
        END
    WHERE id = p_dag_id
      AND (state IS DISTINCT FROM v_new_state
           OR (v_new_state IN ('completed', 'failed') AND completed_on IS NULL));

    RETURN v_new_state;
END;
$$;
