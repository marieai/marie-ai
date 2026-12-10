-- Current definition. Earlier definitions remain immutable deployment history.
CREATE OR REPLACE FUNCTION {schema}.resolve_dag_state(p_dag_id UUID)
RETURNS TEXT
LANGUAGE plpgsql
AS
$$
DECLARE
    v_any_failed    BOOLEAN;
    v_all_done      BOOLEAN;
    v_new_state     TEXT := NULL;
BEGIN
    -- A competing resolver must commit before we read the children.
    PERFORM 1 FROM {schema}.dag WHERE id = p_dag_id FOR NO KEY UPDATE;
    IF NOT FOUND THEN
        RETURN NULL;
    END IF;

    SELECT EXISTS (
        SELECT 1
        FROM {schema}.job
        WHERE dag_id = p_dag_id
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
