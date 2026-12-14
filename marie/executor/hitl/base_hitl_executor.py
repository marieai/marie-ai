"""Read and complete scheduler gates through the shared assigned-user review queue."""

import asyncio
import os
from uuid import UUID, uuid5

from psycopg.types.json import Jsonb

from marie.executor.marie_executor import MarieExecutor
from marie.query_planner.hitl import (
    HITL_DEFINITIONS,
    HitlApprovalQueryDefinition,
    HitlCorrectionQueryDefinition,
    hitl_route,
)
from marie.query_planner.jsonpath_evaluator import JSONPathEvaluator
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)

ReviewDefinition = HitlApprovalQueryDefinition | HitlCorrectionQueryDefinition


def _scheduler_database_config() -> dict[str, str]:
    settings = {
        'host': ('DATABASE_HOST', 'POSTGRES_HOSTNAME', 'localhost'),
        'port': ('DATABASE_PORT', 'POSTGRES_PORT', '5432'),
        'database': ('DATABASE_NAME', 'POSTGRES_DB', 'postgres'),
        'user': ('DATABASE_USER', 'POSTGRES_USER', 'postgres'),
        'password': ('DATABASE_PASSWORD', 'POSTGRES_PASSWORD', ''),
    }
    if any(name.startswith('MARIE_STUDIO_DB_') for name in os.environ) and not any(
        primary in os.environ or alias in os.environ
        for primary, alias, _ in settings.values()
    ):
        raise ValueError(
            'Replace legacy MARIE_STUDIO_DB_* settings with DATABASE_URL or db_config '
            'pointing to the scheduler PostgreSQL database'
        )
    return {
        field: os.getenv(primary, os.getenv(alias, default))
        for field, (primary, alias, default) in settings.items()
    }


def _automatic_result(spec: ReviewDefinition) -> dict | None:
    if isinstance(spec, HitlApprovalQueryDefinition):
        policy = spec.auto_approve or {}
        confidence = spec.params.get('confidence')
        if confidence is None:
            confidence = (spec.params.get('context_data') or {}).get('confidence')
        if (
            policy.get('enabled') is True
            and spec.approval_type == 'binary'
            and type(confidence) in (float, int)
            and 0 <= confidence <= 1
            and confidence >= policy.get('confidence_threshold', 0.95)
        ):
            return {'decision': 'approve', 'auto_approved': True}
    else:
        policy = spec.auto_validate or {}
        original = spec.params.get('original_data') or {}
        scores = spec.params.get('field_confidences') or {}
        threshold = policy.get('confidence_threshold', 0.9)
        required = {f['key'] for f in spec.fields or [] if f.get('required')}
        if (
            policy.get('enabled') is True
            and original
            and required <= original.keys()
            and not policy.get('exempt_fields')
            and all(
                type(scores.get(k)) in (int, float) and 0 <= threshold <= scores[k] <= 1
                for k in original
            )
        ):
            return {'corrected_data': original, 'auto_validated': True}
    return None


class BaseHitlExecutor(MarieExecutor):
    def __init__(
        self,
        db_config: dict | None = None,
        poll_interval: float = 5,
        max_poll_attempts: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if poll_interval <= 0 or (
            max_poll_attempts is not None and max_poll_attempts < 1
        ):
            raise ValueError(
                'Expected a positive review polling interval and attempt count'
            )
        self.poll_interval = poll_interval
        self.max_poll_attempts = max_poll_attempts
        self._database_url = None if db_config else os.getenv('DATABASE_URL')
        self.db_config = db_config
        if not self._database_url and not self.db_config:
            self.db_config = _scheduler_database_config()
        self.db_pool = AsyncPostgresConnectionPool()
        self._pool_lock = asyncio.Lock()
        self._jsonpath = None

    async def _connect(self) -> None:
        async with self._pool_lock:
            if self.db_pool.is_initialized:
                return
            if self._database_url:
                await self.db_pool.initialize_dsn(self._database_url)
            else:
                await self.db_pool.initialize(self.db_config)

    async def aclose(self) -> None:
        await self.db_pool.close()
        await super().aclose()

    async def review(self, parameters: dict, method: str) -> dict:
        """Resolve the admitted node's policy and wait for a verified review decision."""
        job = UUID(parameters['job_id'])
        dag = UUID(parameters['dag_id'])
        attempt = UUID(parameters['run_attempt_id'])
        if UUID(parameters['node_task_id']) != job:
            raise PermissionError('Node does not match the scheduled job')
        route = hitl_route(method)
        await self._connect()
        polls = 0
        while True:
            async with self.db_pool.acquire() as conn:
                async with conn.transaction():
                    binding = await conn.fetchrow(
                        """SELECT j.name, j.dependencies, j.organization_id::text AS organization_id,
                                  (extract(epoch FROM j.created_on) * 1000000)::bigint AS generation,
                                  j.data->'metadata'->'op_params'->'hitl' AS spec
                           FROM marie_scheduler.job j
                           JOIN marie_scheduler.job_attempt a ON (a.job_id,a.job_name,a.dag_id,a.run_attempt_id,a.run_owner)
                              =(j.id,j.name,j.dag_id,j.run_attempt_id,j.run_owner)
                           JOIN marie_runtime.organization org ON org.id=j.organization_id
                           WHERE j.id=%s AND j.dag_id=%s AND j.run_attempt_id=%s AND j.run_owner=%s
                             AND j.state='active' AND j.run_lease_expires_at>clock_timestamp()
                             AND a.terminal_at IS NULL AND a.recovery_at IS NULL AND a.executor=%s
                             AND j.data->'metadata'->>'on'=%s
                           FOR SHARE OF j,a,org""",
                        job,
                        dag,
                        attempt,
                        parameters['run_owner'],
                        route.split('://')[0],
                        route,
                    )
                    if (
                        not binding
                        or not binding['spec']
                        or binding['spec'].get('method') != method
                    ):
                        raise PermissionError('No active scoped review attempt')
                    spec = HITL_DEFINITIONS[method].model_validate(binding['spec'])
                    spec.validate_params()
                    spec = await self._resolve_input(conn, dag, binding, spec)
                    generation = binding['generation']
                    review_id = uuid5(dag, f'marie:scheduled-review:{job}:{generation}')
                    row = await self._request(
                        conn,
                        review_id,
                        job,
                        dag,
                        binding['organization_id'],
                        generation,
                        spec,
                    )
                    result = await self._decision(
                        conn, row, spec, binding['organization_id']
                    )
            if result is not None:
                if result == 'timeout':
                    raise TimeoutError('Human review expired')
                return {'job_output': {'review_id': str(review_id), **result}}
            polls += 1
            if self.max_poll_attempts is not None and polls >= self.max_poll_attempts:
                raise TimeoutError('Human review is still pending')
            await asyncio.sleep(self.poll_interval)

    async def _resolve_input(
        self,
        conn: AsyncPostgresConnection,
        dag: UUID,
        binding: dict,
        spec: ReviewDefinition,
    ) -> ReviewDefinition:
        key = (
            'context_data'
            if isinstance(spec, HitlApprovalQueryDefinition)
            else 'original_data'
        )
        if not spec.input_source or spec.params.get(key):
            return spec
        if not spec.input_source.startswith(
            ('$.execution_results.', '$.execution_results[')
        ):
            raise ValueError(
                'Review projection must select a completed dependency output'
            )
        parents = await conn.fetch(
            """SELECT id, output FROM marie_scheduler.job
               WHERE dag_id=%s AND name=%s AND id=ANY(%s::uuid[]) AND state='completed'
                 AND organization_id=%s AND output IS NOT NULL FOR SHARE""",
            dag,
            binding['name'],
            binding['dependencies'] or [],
            binding['organization_id'],
        )
        outputs = {str(p['id']): p['output'] for p in parents}
        if self._jsonpath is None:
            self._jsonpath = JSONPathEvaluator()
        projected = self._jsonpath.evaluate(
            spec.input_source, {'execution_results': outputs}
        )
        if not isinstance(projected, dict) or not projected:
            raise ValueError('Review projection must resolve to one nonempty object')
        return spec.model_copy(update={'params': {**spec.params, key: projected}})

    async def _request(
        self,
        conn: AsyncPostgresConnection,
        review_id: UUID,
        job: UUID,
        dag: UUID,
        organization_id: str,
        generation: int,
        spec: ReviewDefinition,
    ) -> dict:
        kind = (
            'approval'
            if isinstance(spec, HitlApprovalQueryDefinition)
            else 'correction'
        )
        policy = spec.model_dump(mode='json')
        # Keep submitted fields separate from trusted review ownership/event keys.
        review_input = spec.params.get('context_data') or {}
        presentation = {'input': review_input} if review_input else {}
        if 'confidence' in review_input:
            presentation['confidence'] = review_input['confidence']
        if spec.params.get('confidence') is not None:
            presentation['confidence'] = spec.params['confidence']
        if kind == 'correction':
            presentation.update(
                original=spec.params.get('original_data', {}),
                fieldConfidences=spec.params.get('field_confidences', {}),
            )
        context = {
            **presentation,
            'source_kind': 'scheduled_job',
            'job_created_at_us': generation,
            'organization_id': organization_id,
            'job_id': str(job),
            'dag_id': str(dag),
        }
        query = """SELECT *, timeout_at <= clock_timestamp() AS expired FROM marie_runtime.hitl_request
                   WHERE id=%s FOR UPDATE"""
        row = await conn.fetchrow(query, review_id)
        if row is None:
            assignment = spec.assigned_to or {}
            users = [UUID(str(uid)) for uid in assignment.get('user_ids', ())]
            roles = assignment.get('roles') or []
            members = await conn.fetch(
                """SELECT m.user_id FROM marie_runtime.organization_membership m
                   JOIN marie_runtime."user" u ON u.id=m.user_id AND u.is_active
                   WHERE m.organization_id=%s::uuid AND m.status='active'
                     AND (m.user_id=ANY(%s::uuid[]) OR m.role::text=ANY(%s::text[]))
                   ORDER BY m.user_id FOR SHARE OF m,u""",
                organization_id,
                users,
                roles,
            )
            assigned = [entry['user_id'] for entry in members]
            automatic = _automatic_result(spec)
            if not set(users).issubset(assigned) or not assigned and automatic is None:
                raise PermissionError(
                    'Review requires active assigned organization members'
                )
            duration = (
                spec.timeout.get('duration_seconds')
                if spec.timeout.get('enabled')
                else None
            )
            if duration is not None and (type(duration) is not int or duration <= 0):
                raise ValueError('Invalid review timeout')
            await conn.execute(
                """INSERT INTO marie_runtime.hitl_request
                   (id,job_id,dag_id,node_task_id,request_type,status,priority,assigned_user_ids,assigned_roles,
                    require_all_approval,title,description,context_data,request_payload,approval_options,default_option,ui_config,
                    timeout_at,timeout_strategy,escalate_user_ids,auto_approved,updated_at)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s::uuid[],%s::text[],%s,%s,%s,%s,%s,%s,%s,%s,
                           clock_timestamp() + %s * interval '1 second',%s,'{}',%s,now())
                   ON CONFLICT (id) DO NOTHING""",
                review_id,
                job,
                dag,
                str(job),
                kind,
                'auto_approved' if automatic else 'pending',
                spec.priority,
                assigned,
                roles,
                assignment.get('require_all_approval', False),
                spec.title,
                spec.description,
                Jsonb(context),
                Jsonb(policy),
                Jsonb(spec.options) if kind == 'approval' and spec.options else None,
                getattr(spec, 'default_option', None),
                Jsonb(spec.ui) if spec.ui else None,
                duration,
                spec.timeout.get('strategy'),
                bool(automatic),
            )
            row = await conn.fetchrow(query, review_id)
        if (
            row['job_id'],
            row['dag_id'],
            row['node_task_id'],
            row['request_type'],
            row['context_data'],
            row['request_payload'],
        ) != (job, dag, str(job), kind, context, policy):
            raise PermissionError('Review identity conflicts with the scheduled node')
        return row

    async def _decision(
        self,
        conn: AsyncPostgresConnection,
        row: dict,
        spec: ReviewDefinition,
        organization_id: str,
    ) -> dict | str | None:
        status = row['status']
        if status == 'auto_approved' and row['auto_approved']:
            automatic = _automatic_result(spec)
            if automatic:
                return automatic
        if status in ('pending', 'in_review') and row['expired']:
            await conn.execute(
                "UPDATE marie_runtime.hitl_request SET status='timeout',updated_at=now() WHERE id=%s",
                row['id'],
            )
            return 'timeout'
        if status in ('pending', 'in_review'):
            return None
        if status == 'timeout':
            return 'timeout'
        if (
            status != 'completed'
            or not row['responded_at']
            or row['timeout_at']
            and row['responded_at'] > row['timeout_at']
        ):
            raise PermissionError('Review has no authorized completion')
        responses = await conn.fetch(
            """SELECT h.user_id,h.decision,h.corrected_data,h.selected_options,m.role::text AS role,
                      (SELECT count(*) FROM marie_runtime.hitl_response WHERE request_id=h.request_id) AS response_count
               FROM marie_runtime.hitl_response h JOIN marie_runtime.organization_membership m ON m.user_id=h.user_id
               JOIN marie_runtime."user" u ON u.id=m.user_id AND u.is_active
               WHERE h.request_id=%s AND m.organization_id=%s::uuid AND m.status='active'
               ORDER BY h.created_at,h.id FOR SHARE OF h,m,u""",
            row['id'],
            organization_id,
        )
        summary = row['response_data'] or {}
        if (
            not responses
            or len(responses) != responses[-1]['response_count']
            or responses[-1]['user_id'] != row['responded_by']
            or any(
                responses[-1][key]
                != summary.get(key, [] if key == 'selected_options' else None)
                for key in ('decision', 'corrected_data', 'selected_options')
            )
        ):
            raise PermissionError(
                'Response does not match the review completion record'
            )
        assignment = spec.assigned_to or {}
        users = {UUID(user) for user in assignment.get('user_ids', ())}
        roles = set(assignment.get('roles', ()))
        assigned = set(row['assigned_user_ids'])
        responders = {r['user_id'] for r in responses}
        if (
            not users <= assigned
            or not responders <= assigned
            or any(
                r['user_id'] not in users and r['role'] not in roles for r in responses
            )
        ):
            raise PermissionError('Response is outside the scheduled assignment')
        if assignment.get('require_all_approval') and responders != assigned:
            raise PermissionError('Missing required reviewer responses')
        if any(r['decision'] == 'reject' for r in responses):
            raise PermissionError('Reviewer rejected the request')
        if isinstance(spec, HitlApprovalQueryDefinition):
            if spec.approval_type == 'binary':
                if any(r['decision'] != 'approve' for r in responses):
                    raise PermissionError('Expected an affirmative approval')
                return {'decision': 'approve'}
            options = {o['value'] for o in spec.options}
            selections = [r['selected_options'] or [r['decision']] for r in responses]
            for choices in selections:
                if (
                    not set(choices) <= options
                    or len(choices) != len(set(choices))
                    or spec.approval_type == 'single_choice'
                    and len(choices) != 1
                ):
                    raise ValueError('Invalid approval selection')
            choices = selections[-1]
            if spec.approval_type == 'multi_choice':
                selections = [sorted(selected) for selected in selections]
            if assignment.get('require_all_approval') and any(
                selection != selections[-1] for selection in selections
            ):
                raise ValueError('Reviewers did not agree on the selected options')
            return {'decision': responses[-1]['decision'], 'selected_options': choices}
        corrected = dict(spec.params.get('original_data') or {})
        for response in responses:
            patch = response['corrected_data']
            if (
                response['decision'] is not None
                or not isinstance(patch, dict)
                or not patch
            ):
                raise ValueError('Expected a nonempty correction')
            if spec.fields and not patch.keys() <= {
                field['key'] for field in spec.fields
            }:
                raise ValueError('Correction contains an undeclared field')
            corrected.update(patch)
        return {'corrected_data': corrected}
