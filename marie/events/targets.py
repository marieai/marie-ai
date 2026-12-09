"""Dispatch a delivery to an operator-registered, scope-bound destination."""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, UUID, uuid5

from jsonschema import Draft202012Validator

from marie.events.json_codec import dumps, loads
from marie.events.target_registry import (
    TargetRegistry,
    TargetRejected,
    platform_messaging_target,
    resolve_registration,
)
from marie.events.target_registry import _digest as _digest
from marie.messaging.publisher import JobEventScope

if TYPE_CHECKING:
    from marie.messaging.worker_targets import WorkerMessagingTargets

logger = logging.getLogger(__name__)


def native_json(value: Any) -> Any:
    """Convert numeric input for a runtime using standard Python JSON."""
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        converted = float(value)
        if Decimal(str(converted)) != value:
            raise TargetRejected('Target cannot represent this JSON number exactly')
        return converted
    if isinstance(value, list):
        return [native_json(item) for item in value]
    if isinstance(value, dict):
        return {key: native_json(item) for key, item in value.items()}
    return value


async def lock_delivery_target(conn, delivery_id, org, tenant) -> None:
    row = await conn.fetchval(
        """SELECT jsonb_build_object('target',target-'retry'-'on_dead'-'ordered','workspace_id',workspace_id)::text
        FROM marie_scheduler.event_delivery WHERE id=$1 AND organization_id=$2 AND tenant_id IS NOT DISTINCT FROM $3::uuid AND status='in_flight'""",
        delivery_id,
        org,
        tenant,
    )
    if row is None:
        raise TargetRejected('No active target admission for this delivery')
    delivery = loads(row)
    await resolve_registration(
        conn,
        delivery['target'],
        org,
        tenant,
        delivery['workspace_id'],
        lock=True,
        pinned=True,
    )


async def persist_execution_receipt(
    conn, identity: tuple[str, str, str | None], execution_id: str
) -> None:
    delivery_id, org, tenant = identity
    await lock_delivery_target(conn, delivery_id, org, tenant)
    recorded = await conn.fetchval(
        """UPDATE marie_scheduler.event_delivery
           SET receipt=jsonb_build_object('execution_id',%s::text,'delivery_id',%s::text)
           WHERE id=%s::uuid AND organization_id=%s::uuid AND tenant_id IS NOT DISTINCT FROM %s::uuid
             AND status='in_flight' AND (receipt IS NULL OR receipt->>'execution_id'=%s)
           RETURNING id""",
        execution_id,
        delivery_id,
        delivery_id,
        org,
        tenant,
        execution_id,
    )
    if not recorded:
        raise RuntimeError('Event delivery no longer accepts scheduler admission')


class SchedulerTargetDispatcher(TargetRegistry):
    def __init__(
        self,
        job_scheduler,
        pool,
        *,
        fabric_group_id: str | None = None,
        messaging_targets: WorkerMessagingTargets | None = None,
    ) -> None:
        super().__init__(pool)
        self.scheduler = job_scheduler
        self.fabric = fabric_group_id
        self.messaging_targets = messaging_targets

    def _messaging(self, transport: str) -> WorkerMessagingTargets:
        if (
            self.messaging_targets is None
            or transport not in self.messaging_targets.enabled
        ):
            raise TargetRejected('Messaging transport unavailable')
        return self.messaging_targets

    async def validate_platform_target(self, target: dict) -> dict:
        resolved = platform_messaging_target(target, self.fabric)
        self._messaging(resolved['binding'])
        return resolved

    async def validate_target(
        self,
        target: dict,
        *,
        organization_id,
        tenant_id=None,
        workspace_id=None,
        conn=None,
    ) -> dict:
        resolved, binding = await resolve_registration(
            conn or self.pool,
            target,
            organization_id,
            tenant_id,
            workspace_id,
            lock=conn is not None,
            messaging_fabric=self.fabric,
        )
        if binding['type'] == 'messaging':
            self._messaging(binding['transport'])
        return resolved

    async def __call__(
        self,
        delivery_id,
        target,
        event,
        payload,
        *,
        organization_id,
        tenant_id,
        workspace_id=None,
    ) -> dict:
        delivery_id = str(UUID(str(delivery_id)))
        if organization_id is None:
            if tenant_id is not None or workspace_id is not None:
                raise TargetRejected('Incomplete event delivery scope')
            if 'delivery_fabric' not in target:
                raise TargetRejected('Platform delivery has no pinned fabric')
            await self.validate_platform_target(target)
            if event.get('fabricgroupid') != target['delivery_fabric']:
                raise TargetRejected('Platform event belongs to another fabric')
            return await self._messaging(target['binding']).deliver(
                target['binding'],
                delivery_id,
                event,
                payload,
                organization_id=None,
                tenant_id=None,
                workspace_id=None,
            )
        if 'binding_digest' not in target:
            raise TargetRejected('Event delivery has no pinned registration')
        target, binding = await resolve_registration(
            self.pool,
            target,
            organization_id,
            tenant_id,
            workspace_id,
            pinned=True,
            messaging_fabric=self.fabric,
        )
        if 'input_schema' in binding and not Draft202012Validator(
            binding['input_schema']
        ).is_valid(payload):
            raise TargetRejected(
                'Transformed input does not match the registered schema'
            )
        # Registration ownership and the tenant carried by this delivery are independent.
        signing_tenant = binding.get('tenant_id')
        binding = {**binding, 'tenant_id': str(tenant_id) if tenant_id else None}
        kind = binding['type']
        if kind == 'messaging':
            return await self._messaging(binding['transport']).deliver(
                binding['transport'],
                delivery_id,
                event,
                payload,
                organization_id=organization_id,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            )
        if kind in {'job', 'dag', 'agent'}:
            return await self._admit(
                delivery_id, target, binding, event, payload, workspace_id
            )
        if kind == 'resume':
            return await self._resume(
                delivery_id, binding, event, payload, workspace_id
            )
        if kind == 'human_review':
            depth = event.get('mariedepth', 0)
            if type(depth) is not int or not 0 <= depth < 16:
                raise TargetRejected('Invalid or exhausted workflow event depth')
            from marie.events.review import admit_review

            return await admit_review(
                self.scheduler.repository._pool,
                delivery_id,
                binding,
                event,
                payload,
                workspace_id,
            )
        if kind in {'http', 'grpc'}:
            from marie.events.transports import send_grpc, send_webhook

            if kind == 'grpc':
                return await send_grpc(binding, delivery_id, payload)
            transformed = any(
                k in target for k in ('input', 'input_path', 'input_paths')
            )
            from marie.events.signing_keys import unseal

            secret = unseal(
                binding.pop('_signing_ciphertext'),
                organization_id=str(organization_id),
                tenant_id=signing_tenant,
                registration_id=target['binding_id'],
                purpose='target',
            )
            return await send_webhook(
                binding, delivery_id, payload, transformed, signing_secret=secret
            )
        if kind != 'log':
            raise TargetRejected(f'Unsupported delivery target type: {kind}')
        logger.info(
            'Event delivery %s source=%r id=%r',
            delivery_id,
            event['source'],
            event['id'],
        )
        return {'delivery_id': delivery_id}

    async def _resume(
        self,
        delivery_id: str,
        binding: dict[str, Any],
        event: dict[str, Any],
        payload: Any,
        workspace_id: str | None,
    ) -> dict[str, Any]:
        from psycopg.types.json import Jsonb

        from marie.events.review import (
            lock_suspension,
            suspension_marker,
            validate_suspension_review,
        )
        from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

        if self.fabric != binding['fabric_group_id']:
            raise TargetRejected('Resume target requires a different scheduler fabric')
        marker = suspension_marker(payload)
        org, tenant = binding['organization_id'], binding['tenant_id']
        pool = self.scheduler.repository._pool
        async with pool.acquire() as conn, conn.transaction():
            record = await lock_suspension(
                conn, marker['id'], org, tenant, workspace_id
            )
            await lock_delivery_target(conn, delivery_id, org, tenant)
            delivered = await conn.fetchval(
                '''SELECT event=%s::jsonb AND input=%s::jsonb FROM marie_scheduler.event_delivery
                   WHERE id=%s::uuid AND organization_id=%s::uuid AND tenant_id IS NOT DISTINCT FROM %s::uuid
                     AND workspace_id IS NOT DISTINCT FROM %s::uuid AND status='in_flight'
                   FOR UPDATE''',
                Jsonb(event, dumps=dumps),
                Jsonb(payload, dumps=dumps),
                delivery_id,
                org,
                tenant,
                workspace_id,
            )
            if not delivered:
                raise TargetRejected('Resume event differs from its durable delivery')
            if (
                (
                    record['legacy']
                    and payload.get('generation') != record['legacy']['generation']
                )
                or record['queue'] != binding['queue']
                or record['fabric_group_id'] != binding['fabric_group_id']
            ):
                raise TargetRejected(
                    'Suspension does not match the registered execution scope'
                )
            if record['reason'] == 'human_approval':
                if not binding.get('approval_binding'):
                    raise TargetRejected(
                        'Human approval requires a registered review binding'
                    )
                await validate_suspension_review(
                    conn, event, payload, record, binding, workspace_id
                )
            elif binding.get('approval_binding'):
                raise TargetRejected(
                    'Review binding cannot resume another suspension reason'
                )
            try:
                receipt = await SuspensionStore(pool).resume(
                    marker['id'],
                    event=event,
                    organization_id=org,
                    connection=conn,
                )
            except SuspensionConflict as error:
                raise TargetRejected(str(error)) from error
            receipt = {**receipt, 'delivery_id': delivery_id}
            accepted = await conn.fetchval(
                '''UPDATE marie_scheduler.event_delivery SET receipt=%s::jsonb
                   WHERE id=%s::uuid AND organization_id=%s::uuid AND tenant_id IS NOT DISTINCT FROM %s::uuid
                     AND status='in_flight' AND (receipt IS NULL OR receipt=%s::jsonb)
                   RETURNING id''',
                Jsonb(receipt),
                delivery_id,
                org,
                tenant,
                Jsonb(receipt),
            )
            if not accepted:
                raise TargetRejected('Resume delivery no longer accepts this receipt')
            return receipt

    async def _admit(self, delivery_id, target, binding, event, payload, workspace_id):
        from marie.sensors.daemon.worker import build_work_info
        from marie.sensors.types import RunRequest

        if self.fabric != binding['fabric_group_id']:
            raise RuntimeError('Target requires a different scheduler fabric')
        if not isinstance(payload, dict):
            raise TargetRejected('Workflow target input must be a JSON object')
        queue = binding['queue']
        sensor_id = str(
            uuid5(NAMESPACE_URL, f"marie:event-binding:{target['binding_digest']}")
        )
        key = f'delivery:{delivery_id}'
        planner = binding.get('planner', queue)
        work = build_work_info(
            RunRequest(run_key=key, job_name=queue),
            sensor_id,
            target['binding'],
            queue,
            None,
        )
        identity = (delivery_id, binding['organization_id'], binding['tenant_id'])
        async with self.scheduler.repository._pool.acquire() as conn:
            recorded = await conn.fetchval(
                """SELECT receipt FROM marie_scheduler.event_delivery WHERE id=%s::uuid
                   AND organization_id=%s::uuid AND tenant_id IS NOT DISTINCT FROM %s::uuid""",
                *identity,
            )
        if recorded:
            if recorded != {'execution_id': work.id, 'delivery_id': delivery_id}:
                raise TargetRejected('Delivery has a different admission receipt')
            return recorded
        if approval_binding := binding.get('approval_binding'):
            from marie.events.review import approved_input

            try:
                review_id = str(UUID(str(payload['review_id'])))
                document = payload['document_id']
                revision = payload['document_revision']
                if (
                    type(revision) is not int
                    or revision < 1
                    or not isinstance(document, str)
                ):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                raise TargetRejected(
                    'A review and document revision are required for this agent'
                ) from None
            if (
                event.get('id') != review_id
                or event.get('type') != 'ai.marie.review.completed.v1'
                or not isinstance(event.get('data'), dict)
                or event['data'].get('decision') != 'approve'
            ):
                raise TargetRejected(
                    'Final approval must come from the registered review authority'
                )
            work._event_approval = (
                review_id,
                identity[1],
                identity[2],
                str(workspace_id) if workspace_id else None,
                approval_binding,
                document,
                revision,
                event['source'],
            )
            async with self.scheduler.repository._pool.acquire() as conn:
                payload = await approved_input(conn, work._event_approval)
        payload = native_json(payload)
        work._event_delivery = identity
        chain = event.get('mariedepth', 0)
        if type(chain) is not int or not 0 <= chain < 16:
            raise TargetRejected('Invalid or exhausted workflow event depth')
        work._job_event_scope = JobEventScope.from_binding(
            {**binding, 'workspace_id': workspace_id}
        )
        work._job_event_depth = chain + 1
        work.data['run_config'] = payload
        work.data['metadata'] = {
            'organization_id': binding['organization_id'],
            **(
                {'tenant_id': tenant, 'project_id': tenant}
                if (tenant := binding['tenant_id'])
                else {}
            ),
            'fabric_group_id': binding['fabric_group_id'],
            'ref_type': 'event_delivery',
            'ref_id': delivery_id,
            'planner': planner,
            'event_input': payload,
            **({'workspace_id': str(workspace_id)} if workspace_id else {}),
        }
        work.data['hitl_scope'] = {
            field: work.data['metadata'][field]
            for field in ('organization_id', 'tenant_id', 'workspace_id')
            if field in work.data['metadata']
        }
        work.data['event_binding'] = target['binding']
        work.data['event_origin'] = {
            'source': event['source'],
            'id': event['id'],
            'correlationid': event.get('correlationid') or delivery_id,
            'depth': chain,
        }
        work.routing_fabric_group_id = binding['fabric_group_id']
        work.priority = int(binding.get('priority', 0))
        if binding['type'] in {'dag', 'agent'}:
            from marie.events.workflows import pinned_plan

            work._event_plan = pinned_plan(binding, work.id, payload, delivery_id)
        execution = await self.scheduler.submit_sensor_job(work)
        if execution != work.id:
            raise RuntimeError('Scheduler did not confirm the reserved execution')
        return {'execution_id': execution, 'delivery_id': delivery_id}
