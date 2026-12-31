"""Dispatch a delivery to a destination registered by its organization."""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, UUID, uuid5

from jsonschema import Draft202012Validator

from marie.events.json_codec import dumps, loads
from marie.events.routing import DELIVERY_LOOKUP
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


async def lock_delivery_target(conn, delivery_id, org) -> None:
    """Hold the pinned registration of an in-flight delivery owned by ``org``."""
    row = await conn.fetchval(
        f"""SELECT (hydrated.target-'retry'-'on_dead'-'ordered')::text
        FROM marie_scheduler.event_delivery d CROSS JOIN {DELIVERY_LOOKUP}
        WHERE d.id=$1 AND d.organization_id=$2 AND d.status='in_flight'""",
        delivery_id,
        org,
    )
    if row is None:
        raise TargetRejected('No active target admission for this delivery')
    await resolve_registration(conn, loads(row), org, lock=True, pinned=True)


async def persist_execution_receipt(
    conn, identity: tuple[str, str], execution_id: str
) -> None:
    delivery_id, org = identity
    await lock_delivery_target(conn, delivery_id, org)
    recorded = await conn.fetchval(
        """UPDATE marie_scheduler.event_delivery
           SET receipt=jsonb_build_object('execution_id',%s::text,'delivery_id',%s::text)
           WHERE id=%s::uuid AND organization_id=%s::uuid
             AND status='in_flight' AND (receipt IS NULL OR receipt->>'execution_id'=%s)
           RETURNING id""",
        execution_id,
        delivery_id,
        delivery_id,
        org,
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
        conn=None,
    ) -> dict:
        resolved, binding = await resolve_registration(
            conn or self.pool,
            target,
            organization_id,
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
    ) -> dict:
        delivery_id = str(UUID(str(delivery_id)))
        if organization_id is None:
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
            )
        if 'binding_digest' not in target:
            raise TargetRejected('Event delivery has no pinned registration')
        target, binding = await resolve_registration(
            self.pool,
            target,
            organization_id,
            pinned=True,
            messaging_fabric=self.fabric,
        )
        if 'input_schema' in binding and not Draft202012Validator(
            binding['input_schema']
        ).is_valid(payload):
            raise TargetRejected(
                'Transformed input does not match the registered schema'
            )
        kind = binding['type']
        if kind == 'messaging':
            return await self._messaging(binding['transport']).deliver(
                binding['transport'],
                delivery_id,
                event,
                payload,
                organization_id=organization_id,
            )
        if kind in {'job', 'dag'}:
            return await self._admit(delivery_id, target, binding, event, payload)
        if kind == 'resume':
            return await self._resume(delivery_id, binding, event, payload)
        if kind == 'blackboard':
            from marie.events.board_starts import admit_event

            if self.fabric != binding['fabric_group_id'] or payload != event.get(
                'data'
            ):
                raise TargetRejected('Invalid board destination or payload')
            return await admit_event(
                self.pool, delivery_id, organization_id, binding, event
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
                registration_id=target['binding_id'],
                purpose='target',
            )
            signatures = {'signing_secret': secret}
            if previous := binding.pop('_previous_ciphertext', None):
                signatures['next_secret'] = secret
                signatures['signing_secret'] = unseal(
                    previous,
                    organization_id=str(organization_id),
                    registration_id=target['binding_id'],
                    purpose='target',
                )
            return await send_webhook(
                binding, delivery_id, payload, transformed, **signatures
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
        org = binding['organization_id']
        pool = self.scheduler.repository._pool
        async with pool.acquire() as conn, conn.transaction():
            record = await lock_suspension(conn, marker['id'], org)
            await lock_delivery_target(conn, delivery_id, org)
            delivered = await conn.fetchval(
                f'''SELECT hydrated.event=%s::jsonb AND d.input=%s::jsonb FROM marie_scheduler.event_delivery d
                   CROSS JOIN {DELIVERY_LOOKUP}
                   WHERE d.id=%s::uuid AND d.organization_id=%s::uuid AND d.status='in_flight'
                   FOR UPDATE OF d''',
                Jsonb(event, dumps=dumps),
                Jsonb(payload, dumps=dumps),
                delivery_id,
                org,
            )
            if not delivered:
                raise TargetRejected('Resume event differs from its durable delivery')
            if (
                record['queue'] != binding['queue']
                or record['fabric_group_id'] != binding['fabric_group_id']
            ):
                raise TargetRejected(
                    'Suspension does not match the registered queue and fabric'
                )
            if record['reason'] == 'human_approval':
                if not binding.get('approval_binding'):
                    raise TargetRejected(
                        'Human approval requires a registered review binding'
                    )
                await validate_suspension_review(conn, event, payload, record, binding)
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
                   WHERE id=%s::uuid AND organization_id=%s::uuid
                     AND status='in_flight' AND (receipt IS NULL OR receipt=%s::jsonb)
                   RETURNING id''',
                Jsonb(receipt),
                delivery_id,
                org,
                Jsonb(receipt),
            )
            if not accepted:
                raise TargetRejected('Resume delivery no longer accepts this receipt')
            return receipt

    async def _admit(self, delivery_id, target, binding, event, payload):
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
        work = build_work_info(
            RunRequest(run_key=key, job_name=queue),
            sensor_id,
            target['binding'],
            queue,
            None,
        )
        identity = (delivery_id, binding['organization_id'])
        async with self.scheduler.repository._pool.acquire() as conn:
            recorded = await conn.fetchval(
                """SELECT receipt FROM marie_scheduler.event_delivery WHERE id=%s::uuid
                   AND organization_id=%s::uuid""",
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
                    'A review and document revision are required for this workflow'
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
        work._job_event_scope = JobEventScope.from_binding(binding)
        if work._job_event_scope is not None:
            work._organization_id = work._job_event_scope.organization_id
        work._job_event_depth = chain + 1
        work.data['run_config'] = payload
        work.data['metadata'] = {
            'organization_id': binding['organization_id'],
            'fabric_group_id': binding['fabric_group_id'],
            'ref_type': 'event_delivery',
            'ref_id': delivery_id,
            'planner': binding['planner'],
            'event_input': payload,
        }
        work.data['event_binding'] = target['binding']
        work.data['event_origin'] = {
            'type': event.get('type'),
            'source': event['source'],
            'id': event['id'],
            'correlationid': event.get('correlationid') or delivery_id,
            'depth': chain,
        }
        work.routing_fabric_group_id = binding['fabric_group_id']
        work.priority = int(binding.get('priority', 0))
        if binding['type'] == 'dag':
            from marie.events.workflows import pinned_plan

            work._event_plan = pinned_plan(binding, work.id)
        execution = await self.scheduler.submit_sensor_job(work)
        if execution != work.id:
            raise RuntimeError('Scheduler did not confirm the reserved execution')
        return {'execution_id': execution, 'delivery_id': delivery_id}
