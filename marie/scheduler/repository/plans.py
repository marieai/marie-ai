from functools import lru_cache
from typing import Any, Dict

from marie.scheduler.state import WorkState
from marie.scheduler.util import validate_queue_scope
from psycopg import sql
from psycopg.types.json import Jsonb


def try_set_maintenance_time(schema: str, maintenance_state_interval_seconds: int):
    return try_set_timestamp(
        schema, "maintained_on", maintenance_state_interval_seconds
    )


def try_set_monitor_time(schema: str, monitor_state_interval_seconds: int):
    return try_set_timestamp(schema, "monitored_on", monitor_state_interval_seconds)


def try_set_cron_time(schema: str, cron_state_interval_seconds: int):
    return try_set_timestamp(schema, "cron_on", cron_state_interval_seconds)


def try_set_timestamp(schema: str, column: str, interval: int) -> str:
    return f"""
    UPDATE {schema}.version SET {column} = now()
    WHERE EXTRACT(EPOCH FROM (now() - COALESCE({column}, now() - interval '1 week'))) > {interval}
    RETURNING true
    """


def _literal(value: Any) -> str:
    return sql.Literal(value).as_string()


def _jsonb_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    return sql.Literal(Jsonb(value)).as_string()


def insert_jobs(schema: str) -> str:
    return f"""
        WITH jobs AS (
            SELECT *
            FROM jsonb_to_recordset(%s::jsonb) AS job (
                id uuid,
                dag_id uuid,
                name text,
                priority integer,
                data jsonb,
                retry_limit integer,
                retry_delay integer,
                retry_backoff boolean,
                start_after timestamptz,
                expire_in_seconds integer,
                keep_until timestamptz,
                dependencies jsonb,
                job_level integer,
                soft_sla timestamptz,
                hard_sla timestamptz,
                organization_id uuid,
                llm_routing_ready boolean
            )
        )
        INSERT INTO {schema}.job (
            id,
            dag_id,
            name,
            priority,
            state,
            data,
            start_after,
            expire_in,
            keep_until,
            retry_limit,
            retry_delay,
            retry_backoff,
            policy,
            dependencies,
            job_level,
            soft_sla,
            hard_sla,
            organization_id,
            llm_routing_ready
        )
        SELECT
            job.id,
            job.dag_id,
            job.name,
            job.priority,
            '{WorkState.CREATED.value}'::{schema}.job_state,
            job.data,
            job.start_after,
            CASE
                WHEN job.expire_in_seconds IS NOT NULL
                    THEN make_interval(secs => job.expire_in_seconds)
                WHEN queue.expire_seconds IS NOT NULL
                    THEN queue.expire_seconds * interval '1 second'
                ELSE interval '60 seconds'
            END,
            job.keep_until,
            COALESCE(job.retry_limit, queue.retry_limit, 2),
            CASE
                WHEN COALESCE(job.retry_backoff, queue.retry_backoff, false)
                    THEN GREATEST(
                        COALESCE(job.retry_delay, queue.retry_delay, 2),
                        1
                    )
                ELSE COALESCE(job.retry_delay, queue.retry_delay, 2)
            END,
            COALESCE(job.retry_backoff, queue.retry_backoff, false),
            queue.policy,
            COALESCE(job.dependencies, '[]'::jsonb),
            job.job_level,
            job.soft_sla,
            job.hard_sla,
            job.organization_id,
            COALESCE(job.llm_routing_ready, true)
        FROM jobs job
        JOIN {schema}.queue queue ON job.name = queue.name
        JOIN {schema}.dag parent ON parent.id = job.dag_id
            AND parent.submission_name = job.name AND parent.submission_name <> ''
        ON CONFLICT DO NOTHING
        RETURNING id
    """


def insert_llm_routes(schema: str) -> str:
    return f"""
        WITH routes AS (
            SELECT *
            FROM jsonb_to_recordset(%s::jsonb) AS route (
                work_unit_id uuid,
                job_id uuid,
                fabric_group_id text,
                policy_generation bigint,
                policy_digest text,
                rule_digest text,
                normalized_fact_digest text,
                effective_page_count integer,
                pool_id text,
                logical_endpoint_group_id text,
                endpoint_revision text,
                estimator_version text,
                routing_source text,
                routing_actor text,
                routing_reason text,
                route_digest text,
                payload jsonb
            )
        ), locked_policy AS MATERIALIZED (
            SELECT config.fabric_group_id, config.active_policy_generation,
                   generation.policy_digest
            FROM {schema}.llm_queue_fabric_config config
            JOIN {schema}.llm_queue_policy_generation generation
              ON generation.fabric_group_id = config.fabric_group_id
             AND generation.generation = config.active_policy_generation
            WHERE config.fabric_group_id IN (SELECT fabric_group_id FROM routes)
            ORDER BY config.fabric_group_id
            FOR SHARE OF config
        ), current_routes AS (
            SELECT route.* FROM routes route
            JOIN locked_policy config
              ON config.fabric_group_id = route.fabric_group_id
             AND config.active_policy_generation = route.policy_generation
             AND config.policy_digest = route.policy_digest
        ), inserted_routes AS (
            INSERT INTO {schema}.llm_job_route (
                work_unit_id, job_id, fabric_group_id, policy_generation,
                policy_digest, rule_digest, normalized_fact_digest,
                effective_page_count, pool_id, logical_endpoint_group_id,
                endpoint_revision, estimator_version, routing_source,
                routing_actor, routing_reason
            )
            SELECT
                work_unit_id, job_id, fabric_group_id, policy_generation,
                policy_digest, rule_digest, normalized_fact_digest,
                effective_page_count, pool_id, logical_endpoint_group_id,
                endpoint_revision, estimator_version, routing_source,
                routing_actor, routing_reason
            FROM current_routes
            RETURNING work_unit_id
        )
        INSERT INTO {schema}.llm_routing_outbox (
            work_unit_id, route_digest, payload
        )
        SELECT route.work_unit_id, route.route_digest, route.payload
        FROM routes route
        JOIN inserted_routes inserted USING (work_unit_id)
        RETURNING work_unit_id
    """


def insert_dag(schema: str, *, agent_turn: bool = False) -> str:
    conflict = "ON CONFLICT DO NOTHING"
    if agent_turn:
        # The reservation serializes sends. Reopen only a fully settled session.
        conflict = f"""
        ON CONFLICT (event_organization_id, agent_session_id)
            WHERE agent_session_id IS NOT NULL
        DO UPDATE SET
            state = 'created', started_on = NULL, completed_on = NULL, duration = NULL,
            updated_on = clock_timestamp(), sla_miss_logged = false,
            soft_sla = excluded.soft_sla, hard_sla = excluded.hard_sla,
            priority = excluded.priority, ref_id = excluded.ref_id,
            event_depth = excluded.event_depth, policy = excluded.policy,
            agent_turn_job_id = excluded.agent_turn_job_id,
            task_count = dag.task_count + 1,
            serialized_dag = jsonb_set(dag.serialized_dag, '{{nodes}}',
                (dag.serialized_dag->'nodes') || (excluded.serialized_dag->'nodes'))
        WHERE dag.state IN ('completed','failed','cancelled','expired')
          AND dag.submission_name = excluded.submission_name
          AND dag.planner = excluded.planner
          AND dag.ref_id IS DISTINCT FROM excluded.ref_id
          AND NOT EXISTS (SELECT FROM {schema}.job j WHERE j.dag_id=dag.id
                          AND j.state IN ('created','active','retry','suspended'))
        """
    return f"""
        INSERT INTO {schema}.dag (
            id,
            name,
            state,
            serialized_dag,
            soft_sla,
            hard_sla,
            planner,
            priority,
            submission_name,
            project_id,
            ref_type,
            ref_id,
            policy,
            task_count,
            event_organization_id,
            event_depth
            {", agent_session_id, agent_turn_job_id" if agent_turn else ""}
            )
        VALUES (
            %s::uuid,
            %s,
            '{WorkState.CREATED.value}',
            %s,
            %s,
            %s,
            %s,
            %s,
            %s,
            %s,
            %s,
            %s,
            %s,
            %s,
            %s::uuid,
            %s
            {", %s::uuid, %s::uuid" if agent_turn else ""}
            )
        {conflict}
    RETURNING id
    """


def insert_job_search_documents(schema: str) -> str:
    return f"""
        WITH documents AS (
            SELECT *
            FROM jsonb_to_recordset(%s::jsonb) AS document (
                job_id uuid,
                queue_name text,
                dag_id uuid,
                planner text,
                job_name text,
                node_label text,
                ref_id text,
                ref_type text,
                asset_uri text,
                metadata_queue_id text,
                layout text,
                mode text,
                policy text,
                method text,
                endpoint text,
                executor text,
                model_name text,
                search_text text
            )
        )
        INSERT INTO {schema}.job_search_document (
            job_id,
            queue_name,
            dag_id,
            planner,
            job_name,
            node_label,
            ref_id,
            ref_type,
            asset_uri,
            metadata_queue_id,
            layout,
            mode,
            policy,
            method,
            endpoint,
            executor,
            model_name,
            search_text
        )
        SELECT
            document.job_id,
            document.queue_name,
            document.dag_id,
            document.planner,
            document.job_name,
            document.node_label,
            document.ref_id,
            document.ref_type,
            document.asset_uri,
            document.metadata_queue_id,
            document.layout,
            document.mode,
            document.policy,
            document.method,
            document.endpoint,
            document.executor,
            document.model_name,
            document.search_text
        FROM documents document
        ON CONFLICT (queue_name, job_id) DO UPDATE
        SET
            dag_id = EXCLUDED.dag_id,
            planner = EXCLUDED.planner,
            job_name = EXCLUDED.job_name,
            node_label = EXCLUDED.node_label,
            ref_id = EXCLUDED.ref_id,
            ref_type = EXCLUDED.ref_type,
            asset_uri = EXCLUDED.asset_uri,
            metadata_queue_id = EXCLUDED.metadata_queue_id,
            layout = EXCLUDED.layout,
            mode = EXCLUDED.mode,
            policy = EXCLUDED.policy,
            method = EXCLUDED.method,
            endpoint = EXCLUDED.endpoint,
            executor = EXCLUDED.executor,
            model_name = EXCLUDED.model_name,
            search_text = EXCLUDED.search_text,
            updated_on = now()
        RETURNING job_id
    """


def load_dag(schema: str, dag_id: str) -> str:
    return f"""
        SELECT serialized_dag FROM {schema}.dag WHERE id = {_literal(dag_id)}::uuid
    """


def create_queue(schema: str, queue_name: str, options: Dict[str, str]) -> str:
    return f"""
            SELECT {schema}.create_queue({_literal(queue_name)}, '{{"retry_limit":2}}'::json)
           """


def delete_queue(schema: str, queue_name: str) -> str:
    return f"SELECT {schema}.delete_queue({_literal(queue_name)})"


def version_table_exists(schema: str) -> str:
    return f"SELECT to_regclass('{schema}.version') as name"


def insert_version(schema: str, version: str) -> str:
    query = (
        f"INSERT INTO {schema}.version(version) VALUES ({_literal(str(version))}) "
        "ON CONFLICT DO NOTHING"
    )
    return query


def count_job_states(schema: str):
    """
    Count the number of jobs in each state.
    """
    return f"SELECT * FROM {schema}.count_job_states()"


def count_dag_states(schema: str):
    """
    Count the number of dags in each state.
    """
    return f"SELECT * FROM {schema}.count_dag_states()"


def cancel_jobs(schema: str, name: str, ids: list):
    ids_string = "ARRAY[" + ",".join(_literal(str(_id)) for _id in ids) + "]"
    nonterminal = "', '".join(
        [
            WorkState.CREATED.value,
            WorkState.RETRY.value,
            WorkState.ACTIVE.value,
            WorkState.SUSPENDED.value,
        ]
    )

    return f"""
    WITH results AS (
      UPDATE {schema}.job AS job
      SET completed_on = now(),
          state = '{WorkState.CANCELLED.value}',
          lease_owner = NULL,
          lease_expires_at = NULL,
          run_owner = NULL,
          run_attempt_id = NULL,
          run_lease_expires_at = NULL
      WHERE name = {_literal(name)}
        AND id IN (SELECT UNNEST({ids_string}::uuid[]))
        AND state::text IN ('{nonterminal}')
        AND job.sandbox->>'published' IS NULL
      RETURNING 1
    )
    SELECT COUNT(*) FROM results
    """


def cancel_pending_jobs_for_dag(schema: str, dag_id: str, output: dict):
    return f"""
    WITH results AS (
      UPDATE {schema}.job
      SET completed_on = now(),
          state = '{WorkState.CANCELLED.value}',
          output = COALESCE(output, '{{}}'::jsonb) || {_jsonb_literal(output)},
          lease_owner = NULL,
          lease_expires_at = NULL,
          run_owner = NULL,
          run_attempt_id = NULL,
          run_lease_expires_at = NULL
      WHERE dag_id = {_literal(dag_id)}::uuid
        -- Failure propagation only cancels dependent work. Interactive turns
        -- have no dependents and explicit cancellation targets the job by ID.
        AND NOT EXISTS (SELECT FROM {schema}.dag d WHERE d.id={_literal(dag_id)}::uuid
                        AND d.agent_session_id IS NOT NULL)
        AND state IN ('{WorkState.CREATED.value}', '{WorkState.RETRY.value}', '{WorkState.SUSPENDED.value}')
      RETURNING id
    )
    SELECT COUNT(*) FROM results
    """


def resume_jobs(schema: str, name: str, ids: list):
    ids_string = "ARRAY[" + ",".join(_literal(str(_id)) for _id in ids) + "]"

    return f"""
    WITH results AS (
      UPDATE {schema}.job
      SET completed_on = NULL,
          state = '{WorkState.CREATED.value}'
      WHERE name = {_literal(name)}
        AND id IN (SELECT UNNEST({ids_string}::uuid[]))
        AND state = '{WorkState.CANCELLED.value}'
      RETURNING 1
    )
    SELECT COUNT(*) FROM results
    """


def mark_as_active_jobs(
    schema: str, name: str, ids: list, include_metadata: bool = False
):
    ids_string = "ARRAY[" + ",".join(_literal(str(_id)) for _id in ids) + "]"

    return f"""
    WITH next AS (
        SELECT id
        FROM {schema}.job
        WHERE name = {_literal(name)} AND id IN (SELECT UNNEST({ids_string}::uuid[]))
    )
    UPDATE {schema}.job j SET
        state = '{WorkState.ACTIVE.value}',
        started_on = now(),
        retry_count = CASE WHEN started_on IS NOT NULL THEN retry_count + 1 ELSE retry_count END
    FROM next
    WHERE name = {_literal(name)} AND j.id = next.id
    RETURNING j.{'*' if include_metadata else 'id,name, priority,state,retry_limit,start_after,expire_in,data,retry_delay,retry_backoff,keep_until'}
    """


def dag_queue_predicate(
    schema: str, alias: str, subscribed_queues: frozenset[str] | None
) -> str:
    """Build the shared restricted-consumer predicate for a durable DAG."""
    validate_queue_scope(subscribed_queues)
    if subscribed_queues is None:
        return "TRUE"
    queues = ",".join(_literal(name) for name in sorted(subscribed_queues))
    return _restricted_dag_queue_predicate(schema, alias, f"ARRAY[{queues}]")


def _restricted_dag_queue_predicate(schema: str, alias: str, queues: str) -> str:
    return f"""{alias}.submission_name = ANY({queues}::text[])
        AND EXISTS (SELECT 1 FROM {schema}.job child WHERE child.dag_id = {alias}.id)
        AND NOT EXISTS (
            SELECT 1 FROM {schema}.job mismatch
            WHERE mismatch.dag_id = {alias}.id
              AND mismatch.name IS DISTINCT FROM {alias}.submission_name
        )"""


def mark_as_active_dags(
    schema: str,
    ids: list,
    include_metadata: bool = False,
    *,
    subscribed_queues: frozenset[str] | None,
    return_event_scope: bool = False,
    confirm_started: bool = False,
) -> str:
    ids_string = "ARRAY[" + ",".join(_literal(str(_id)) for _id in ids) + "]"
    scope = dag_queue_predicate(schema, "dag", subscribed_queues)
    if confirm_started and len(ids) != 1:
        raise ValueError("Shared admission requires one DAG")
    admission = _dag_admission_ctes(
        schema,
        f"id IN (SELECT UNNEST({ids_string}::uuid[]))",
        scope,
        include_metadata,
        return_event_scope,
        confirm_started,
    )
    return f"{admission} SELECT * FROM admission"


@lru_cache(maxsize=32)
def mark_as_active_dag(
    schema: str,
    *,
    restricted: bool,
    confirm_started: bool,
    return_event_scope: bool = False,
    publish_started: bool = False,
) -> str:
    """Bind one DAG activation and optionally publish its started phase atomically."""
    scope = (
        _restricted_dag_queue_predicate(schema, "dag", "$2") if restricted else "TRUE"
    )
    admission = _dag_admission_ctes(
        schema,
        "dag.id = $1::uuid",
        scope,
        False,
        return_event_scope or publish_started,
        confirm_started,
    )
    if not publish_started:
        return f"{admission} SELECT * FROM admission"
    return f"""{admission}
        SELECT has_event_owner, CASE WHEN has_event_owner
            THEN {schema}.event_bus_publish_dag_phase($1::uuid, 'started') END
        FROM admission"""


def _dag_admission_ctes(
    schema: str,
    eligible_ids: str,
    scope: str,
    include_metadata: bool,
    return_event_scope: bool,
    confirm_started: bool,
) -> str:
    columns = "dag.*" if include_metadata else "dag.id, dag.name, dag.state"
    locked_columns = "dag.*" if include_metadata else columns + ", dag.started_on"
    if return_event_scope:
        columns = "dag.event_organization_id IS NOT NULL AS has_event_owner"
        locked_columns = "dag.id, dag.state, dag.started_on, dag.event_organization_id"

    confirmed = needs_exclusive_lock = confirmed_result = ""
    if confirm_started:
        # Choose a lock mode from the statement snapshot. A row changed by a
        # concurrent writer can still hold a shared lock after its recheck fails.
        confirmed = f"""was_started AS MATERIALIZED (
            SELECT id FROM {schema}.dag dag
            WHERE {eligible_ids} AND dag.state = '{WorkState.ACTIVE.value}'
              AND dag.started_on IS NOT NULL
        ), confirmed AS MATERIALIZED (
            SELECT {columns} FROM {schema}.dag dag
            JOIN was_started ON was_started.id = dag.id
            WHERE dag.state = '{WorkState.ACTIVE.value}'
              AND dag.started_on IS NOT NULL AND ({scope})
            FOR SHARE OF dag
        ),"""
        needs_exclusive_lock = "AND NOT EXISTS (SELECT FROM was_started)"
        confirmed_result = "UNION ALL SELECT * FROM confirmed"

    return f"""
    WITH {confirmed} eligible AS MATERIALIZED (
        SELECT {locked_columns}
        FROM {schema}.dag dag
        WHERE {eligible_ids} {needs_exclusive_lock}
          AND state IN ('{WorkState.CREATED.value}', '{WorkState.ACTIVE.value}')
          AND ({scope})
        FOR UPDATE
    ), activated AS (
        UPDATE {schema}.dag dag SET
            started_on = COALESCE(dag.started_on, now()),
            state = '{WorkState.ACTIVE.value}'
        FROM eligible
        WHERE dag.id = eligible.id
          AND dag.state IN ('{WorkState.CREATED.value}', '{WorkState.ACTIVE.value}')
          AND (eligible.state = '{WorkState.CREATED.value}' OR eligible.started_on IS NULL)
        RETURNING {columns}
    ), admission AS (
        SELECT * FROM activated
        UNION ALL
        SELECT {columns} FROM eligible dag
        WHERE dag.state = '{WorkState.ACTIVE.value}' AND dag.started_on IS NOT NULL
        {confirmed_result}
    )
    """


def _complete_jobs_query(
    schema: str, name: str, ids: list, output: dict, state_condition: str
):
    ids_string = "ARRAY[" + ",".join(_literal(str(_id)) for _id in ids) + "]"
    return f"""
    WITH results AS (
      UPDATE {schema}.job
      SET completed_on = now(),
          state = '{WorkState.COMPLETED.value}',
          output = {_jsonb_literal(output)},
          -- clear leases / run ownership 
          lease_owner          = NULL,
          lease_expires_at     = NULL,
          run_owner            = NULL,
          run_lease_expires_at = NULL  
      WHERE name = {_literal(name)}
        AND id IN (SELECT UNNEST({ids_string}::uuid[]))
        AND sandbox IS NULL
        AND {state_condition}
      RETURNING 1
    )
    SELECT COUNT(*) FROM results
    """


def complete_jobs(schema: str, name: str, ids: list, output: dict):
    state_condition = f"state = '{WorkState.ACTIVE.value}'"
    return _complete_jobs_query(schema, name, ids, output, state_condition)


def complete_jobs_by_attempt(
    schema: str,
    name: str,
    ids: list,
    output: dict,
    run_owner: str,
    run_attempt_id: str,
):
    state_condition = (
        f"state = '{WorkState.ACTIVE.value}' "
        f"AND run_owner = {_literal(run_owner)} "
        f"AND run_attempt_id = {_literal(run_attempt_id)}::uuid"
    )
    return _complete_jobs_query(schema, name, ids, output, state_condition)


def complete_jobs_by_id(schema: str, name: str, ids: list, output: dict):
    state_condition = "TRUE"  # No state condition for complete_jobs_by_id
    return _complete_jobs_query(schema, name, ids, output, state_condition)


def fail_jobs_by_id(schema: str, name: str, ids: list, output: dict):
    ids_string = "ARRAY[" + ",".join(_literal(str(_id)) for _id in ids) + "]"
    where = (
        f"name = {_literal(name)} "
        f"AND id IN (SELECT UNNEST({ids_string}::uuid[])) "
        "AND state::text IN ('created', 'retry', 'active')"
    )
    return fail_jobs(schema, where, output)


def fail_jobs_by_attempt(
    schema: str,
    name: str,
    ids: list,
    output: dict,
    run_owner: str,
    run_attempt_id: str,
):
    ids_string = "ARRAY[" + ",".join(_literal(str(_id)) for _id in ids) + "]"
    where = (
        f"name = {_literal(name)} "
        f"AND id IN (SELECT UNNEST({ids_string}::uuid[])) "
        f"AND state = '{WorkState.ACTIVE.value}' "
        f"AND run_owner = {_literal(run_owner)} "
        f"AND run_attempt_id = {_literal(run_attempt_id)}::uuid"
    )
    return fail_jobs(schema, where, output)


def fail_jobs_by_timeout(schema: str):
    where = f"state = '{WorkState.ACTIVE.value}' AND (started_on + expire_in) < now()"
    return fail_jobs(
        schema, where, {"value": {"message": "job failed by timeout in active state"}}
    )


def fail_jobs(schema: str, where: str, output: dict):
    query = f"""
    WITH results AS (
      UPDATE {schema}.job SET
        state = CASE
          WHEN retry_count < retry_limit THEN '{WorkState.RETRY.value}'::{schema}.job_state
          ELSE '{WorkState.FAILED.value}'::{schema}.job_state
          END,
        completed_on = CASE
          WHEN retry_count < retry_limit THEN NULL
          ELSE now()
          END,
        start_after = CASE
          WHEN retry_count = retry_limit THEN start_after
          WHEN NOT retry_backoff THEN now() + retry_delay * interval '1 second'
          ELSE {schema}.exponential_backoff(retry_delay, retry_count)
          END,
        output = {_jsonb_literal(output)},
        -- clear leases / run ownership
        lease_owner          = NULL,
        lease_expires_at     = NULL,
        run_owner            = NULL,
        run_attempt_id       = CASE
          WHEN retry_count < retry_limit THEN NULL
          ELSE run_attempt_id
          END,
        run_lease_expires_at = NULL
      WHERE ({where}) AND sandbox->>'published' IS NULL
      RETURNING *
    ), dlq_jobs AS (
      INSERT INTO {schema}.job (name, dag_id, organization_id, data, output, retry_limit, keep_until)
      SELECT
        dead_letter,
        dag_id,
        organization_id,
        data,
        output,
        retry_limit,
        keep_until + (keep_until - start_after)
      FROM results
      WHERE state = '{WorkState.FAILED.value}'
        AND dead_letter IS NOT NULL
        AND NOT name = dead_letter
    )
    SELECT COUNT(*), (SELECT state::text FROM results LIMIT 1) as final_state FROM results
    """
    return query


def get_active_jobs(schema: str) -> str:
    """
    Get all items in the active state.
    :param schema: The schema name.
    """
    return f"""
    SELECT *
    FROM {schema}.job
    WHERE state = '{WorkState.ACTIVE.value}'
    """
