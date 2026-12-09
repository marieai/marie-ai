"""Execute an operator-configured messaging transport for a leased delivery."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from time import time_ns
from typing import Any
from uuid import UUID

from marie.events.target_registry import MESSAGING_TRANSPORTS, TargetRejected
from marie.events.targets import native_json
from marie.messaging.events import EventMessage
from marie.messaging.grpc_toast_handler import notify_stream_delivery
from marie.messaging.toast_handler import ToastHandler
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


class WorkerMessagingTargets:
    def __init__(
        self,
        pool: AsyncPostgresConnectionPool,
        handlers: Mapping[str, ToastHandler | None],
    ) -> None:
        if set(handlers) - MESSAGING_TRANSPORTS or any(
            (handler is None) != (name == 'grpc_stream')
            for name, handler in handlers.items()
        ):
            raise ValueError('Invalid worker messaging transport configuration')
        self.pool = pool
        self._handlers = dict(handlers)
        self.enabled = frozenset(handlers)

    async def close(self) -> None:
        for handler in self._handlers.values():
            if handler is not None:
                await handler.close()

    async def deliver(
        self,
        name: str,
        delivery_id: str,
        event: dict,
        payload: Any,
        *,
        organization_id: UUID | str | None,
        tenant_id: UUID | str | None,
        workspace_id: UUID | str | None,
    ) -> dict:
        if name not in self.enabled:
            raise TargetRejected('Messaging transport unavailable')
        handler = self._handlers[name]
        if handler is None:
            await notify_stream_delivery(self.pool, delivery_id)
            return {'delivery_id': delivery_id, 'transport': name, 'handoff': 'live'}

        # AMQP topology is selected only by the authenticated delivery scope.
        if organization_id is None:
            scope = 'PLATFORM'
            namespace = f"platform.{event['fabricgroupid']}"
        elif tenant_id is None:
            scope = 'ORGANIZATION'
            namespace = f'organization.{organization_id}'
        else:
            scope = 'TENANT'
            namespace = '.'.join(
                str(value)
                for value in (organization_id, tenant_id, workspace_id)
                if value is not None
            )
        data = event.get('data') or {}
        timestamp = (
            int(datetime.fromisoformat(event['time'].upper()).timestamp() * 1000)
            if event.get('time')
            else time_ns() // 1_000_000
        )
        msg = EventMessage(
            id=delivery_id,
            source=event['source'],
            event=event['type'],
            api_key=namespace,
            jobid=str(data.get('job_id') or event.get('subject') or event['id']),
            jobtag=str(data.get('job_tag') or ''),
            status=str(data.get('status') or 'INFO'),
            timestamp=timestamp,
            payload=native_json(payload),
            scope=scope,
            organization_id=str(organization_id) if organization_id else None,
            tenant_id=str(tenant_id) if tenant_id else None,
            workspace_id=str(workspace_id) if workspace_id else None,
            fabric_group_id=(
                event.get('fabricgroupid') if organization_id is None else None
            ),
        )
        await handler.deliver_once(msg)
        return {'delivery_id': delivery_id, 'transport': name}
