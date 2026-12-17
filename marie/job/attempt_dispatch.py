"""Single-address worker dispatch. Never replay an uncertain RPC."""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Awaitable
from contextlib import suppress
from urllib.parse import urlparse
from uuid import UUID

import grpc

from marie.job.dispatch_confirmation import (
    DispatchCallbacks,
    DispatchRejected,
    DispatchUnresolved,
)
from marie.proto import jina_pb2, jina_pb2_grpc
from marie.serve.networking.utils import get_grpc_channel
from marie.types_core.request.data import DataRequest


def _channel(address: str):
    endpoint = urlparse(address)
    return get_grpc_channel(
        endpoint.netloc or address,
        tls=endpoint.scheme == 'grpcs',
        asyncio=True,
        options={'grpc.enable_retries': 0},
    )


async def discover_capabilities(
    address: str,
) -> tuple[list[str], UUID | None, str | None]:
    """Probe the actual leaf, since a Flow control address may be shared."""
    async with _channel(address) as channel:
        stub = jina_pb2_grpc.JinaDiscoverEndpointsRPCStub(channel)
        call = stub.endpoint_discovery(
            jina_pb2.google_dot_protobuf_dot_empty__pb2.Empty(), timeout=2
        )
        response = await call
        info = dict(list(await call.trailing_metadata()))
        incarnation = info.get('marie-attempt-v1')
        worker = UUID(incarnation) if incarnation is not None else None
        return list(response.endpoints), worker, info.get('marie-claim-endpoint')


async def discover_worker(address: str) -> tuple[list[str], UUID | None]:
    """Recheck the endpoints eligible for a claim immediately before dispatch."""
    endpoints, worker, optional = await discover_capabilities(address)
    if optional:
        endpoints = [endpoint for endpoint in endpoints if endpoint == optional]
    return endpoints, worker


def _probe(
    address: str, probes: dict[str, asyncio.Task] | None
) -> Awaitable[tuple[list[str], UUID | None]]:
    if probes is None:
        return discover_worker(address)

    def discard(done: asyncio.Task) -> None:
        if probes.get(address) is done:
            del probes[address]
        if not done.cancelled():
            done.exception()  # All waiting jobs may have been cancelled.

    # Each address expires independently, even while slower peers are responding.
    task = probes.get(address)
    if task is None or task.done():
        task = asyncio.create_task(discover_worker(address))
        probes[address] = task
        task.add_done_callback(discard)
    return asyncio.shield(task)


async def dispatch(
    request: DataRequest,
    nodes: list[dict],
    callbacks: DispatchCallbacks,
    *,
    probes: dict[str, asyncio.Task] | None = None,
    start: int = 0,
) -> DataRequest:
    """Keep one logical reservation through explicit pre-claim busy replies."""
    if not isinstance(callbacks, DispatchCallbacks) or callbacks.admission is None:
        raise DispatchRejected('Scheduled attempt dispatch required')
    reserve = callbacks.admission.reserve
    endpoint = request.header.exec_endpoint
    executor = request.header.target_executor
    addresses = tuple(
        dict.fromkeys(n['address'] for n in nodes if n['endpoint'] == endpoint)
    )
    workers = await asyncio.gather(
        *(_probe(address, probes) for address in addresses), return_exceptions=True
    )
    leaves = []
    for address, result in zip(addresses, workers, strict=True):
        if isinstance(result, grpc.RpcError) and result.code() in (
            grpc.StatusCode.UNAVAILABLE,
            grpc.StatusCode.DEADLINE_EXCEEDED,
        ):
            continue
        if isinstance(result, BaseException):
            raise DispatchRejected('Failed worker discovery') from result
        endpoints, worker = result
        if worker is None or endpoint not in endpoints:
            raise DispatchRejected('Incompatible attempt leaf')
        leaves.append((address, worker))
    if not leaves:
        raise DispatchRejected('No reachable workers')
    if len({worker for _, worker in leaves}) != len(leaves):
        raise DispatchRejected('Duplicate attempt worker identity')
    epoch = 0

    async def target(worker: UUID | None, token: str) -> None:
        nonlocal epoch
        if not await reserve(epoch, worker, token):
            raise DispatchUnresolved('Stale attempt dispatch')
        epoch += 1

    offset = start % len(leaves)
    for address, worker in leaves[offset:] + leaves[:offset]:
        ctx: dict[str, str | int] = {'deployment': executor, 'address': address}
        token = secrets.token_hex(32)
        await target(worker, token)
        # The worker publishes SERVING before it sends CLAIMED. Prepare only
        # deployment status here. A busy candidate must not confirm this job.
        if callbacks.prepare_target is not None:
            try:
                ctx['deployment_epoch'] = await callbacks.prepare_target(
                    address, executor
                )
            except Exception as exc:
                await target(None, '')
                raise DispatchRejected(
                    f'Cannot prepare deployment status: {exc}'
                ) from exc
        try:
            async with _channel(address) as channel:
                stub = jina_pb2_grpc.JinaSingleDataRequestRPCStub(channel)
                call = stub.process_single_data(
                    request,
                    timeout=330,
                    metadata=(
                        ('marie-worker', str(worker)),
                        ('marie-epoch', str(epoch)),
                        ('marie-proof', token),
                    ),
                )
                outcome = dict(list(await call.initial_metadata())).get(
                    'marie-admission'
                )
                if outcome == 'BUSY_UNCLAIMED':
                    await call
                    continue
                if outcome == 'REFUSED':
                    await call
                    # A refusal is conclusive only if the attempt is still pending.
                    await target(None, '')
                    raise DispatchRejected('Worker refused admission')
                if outcome != 'CLAIMED':
                    await call
                    raise DispatchUnresolved('Missing attempt admission')
                try:
                    await callbacks.before_send(request, ctx)
                    if callbacks.after_send:
                        await callbacks.after_send(request, ctx, None)
                except Exception as exc:
                    # The leaf owns a durable claim. A desired-state write error
                    # can no longer be treated as a rejection before delivery.
                    raise DispatchUnresolved(
                        'Admission acknowledgement failed'
                    ) from exc
                return await call
        except grpc.RpcError as exc:
            with suppress(Exception):
                await callbacks.on_failure(request, ctx, exc)
            # The worker may have accepted the ticket before the stream broke.
            raise DispatchUnresolved('Worker RPC interrupted') from exc
    await target(None, '')
    raise DispatchRejected('BUSY_UNCLAIMED')
