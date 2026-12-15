"""AgentCore HTTP contract, also served over a private Unix socket on Linux."""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from collections.abc import Callable
from contextvars import copy_context
from pathlib import Path
from threading import Event

from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .protocol import MAX_WIRE_BYTES, decode_json, invocation, plugin_stop
from .runner import run_workload


def create_app(
    binary: Path,
    profiles: Path,
    *,
    timeout: float = 60,
    single_session: bool = True,
    scheduled: bool = False,
    approved_profiles: dict[str, str] | None = None,
    plugin: Callable[[str, bytes], dict] | None = None,
) -> Starlette:
    if (
        not binary.is_absolute()
        or not binary.is_file()
        or not os.access(binary, os.X_OK)
        or not profiles.is_absolute()
        or not profiles.is_dir()
    ):
        raise ValueError(
            'Configure an absolute Box Core executable and workload profile directory'
        )
    if not 0 < timeout <= 300:
        raise ValueError('Invalid Box runtime limits')
    active = 0
    spent = False
    stopping: set[asyncio.Future] = set()

    def stopped(task: asyncio.Future) -> None:
        stopping.discard(task)
        if not task.cancelled():
            task.exception()  # Retrieve an exception after the caller has gone.

    async def ping(_: Request) -> JSONResponse:
        return JSONResponse(
            {'status': 'HealthyBusy' if active or stopping else 'Healthy'}
        )

    async def invoke(request: Request) -> JSONResponse:
        nonlocal active, spent
        if spent or (single_session and (active or stopping)):
            return JSONResponse({'error': 'Box runtime at capacity'}, status_code=429)
        spent = scheduled
        active += 1
        deadline = time.monotonic() + timeout
        try:
            async with asyncio.timeout(timeout):
                data = bytearray()
                async for chunk in request.stream():
                    if len(data) + len(chunk) > MAX_WIRE_BYTES:
                        return JSONResponse(
                            {'error': 'Invocation too large'}, status_code=413
                        )
                    data.extend(chunk)
                try:
                    raw = bytes(data)
                    envelope = decode_json(raw) if plugin else None
                    if (
                        plugin
                        and isinstance(envelope, dict)
                        and envelope.keys() == {'action_v1', 'signature'}
                    ):
                        session = request.headers.get(
                            'X-Amzn-Bedrock-AgentCore-Runtime-Session-Id'
                        )
                        if not session:
                            raise ValueError('Missing session')
                        stop = Event()
                        token = plugin_stop.set((stop, deadline))
                        try:
                            turn = asyncio.get_running_loop().run_in_executor(
                                None, copy_context().run, plugin, session, raw
                            )
                        finally:
                            plugin_stop.reset(token)
                        is_application = False
                    else:
                        payload = invocation(raw)
                        if 'session' in payload and not scheduled:
                            raise ValueError('Session requires a scheduled runtime')
                        profile = profiles / payload['workload'] / 'box.toml'
                        if not profile.is_file() or (
                            approved_profiles is not None
                            and approved_profiles.get(payload['workload'])
                            != hashlib.sha256(profile.read_bytes()).hexdigest()
                        ):
                            return JSONResponse(
                                {'error': 'Unknown workload'}, status_code=400
                            )
                        turn = asyncio.create_task(
                            run_workload(binary, profiles, payload)
                        )
                        is_application = True
                except (ValueError, RecursionError):
                    return JSONResponse(
                        {'error': 'Invalid invocation'}, status_code=400
                    )
                try:
                    while not turn.done():
                        if await request.is_disconnected():
                            raise ClientDisconnect()
                        await asyncio.wait((turn,), timeout=0.2)
                    return JSONResponse(
                        {'text': turn.result()} if is_application else turn.result()
                    )
                finally:
                    if is_application:
                        turn.cancel()
                        await asyncio.gather(turn, return_exceptions=True)
                    else:
                        # Cancelling a Future cannot stop a running thread.
                        stop.set()
                        if not turn.done():
                            stopping.add(turn)
                            turn.add_done_callback(stopped)
                        elif not turn.cancelled():
                            turn.exception()
        except TimeoutError:
            return JSONResponse({'error': 'Workload timed out'}, status_code=504)
        except ClientDisconnect:
            return JSONResponse({'error': 'Caller disconnected'}, status_code=499)
        except (ValueError, OSError, RuntimeError, TypeError, KeyError):
            return JSONResponse({'error': 'Box execution failed'}, status_code=502)
        finally:
            active -= 1

    return Starlette(
        routes=[Route('/ping', ping), Route('/invocations', invoke, methods=['POST'])]
    )


def _configured_app(
    *,
    single_session: bool,
    scheduled: bool = False,
    plugin: Callable[[str, bytes], dict] | None = None,
) -> Starlette:
    approved = None
    if scheduled:
        approved = decode_json(
            os.environ['MARIE_SANDBOX_APPLICATION_PROFILES'].encode()
        )
        if not isinstance(approved, dict):
            raise ValueError('Missing application profile allowlist')
    return create_app(
        Path(
            os.getenv(
                'MARIE_SANDBOX_BINARY', os.getenv('MARIE_BOX_BINARY', '/opt/box/box')
            )
        ),
        Path(
            os.getenv(
                'MARIE_SANDBOX_PROFILES',
                os.getenv('MARIE_BOX_PROFILES', '/opt/workloads'),
            )
        ),
        timeout=float(
            os.getenv('MARIE_SANDBOX_TIMEOUT', os.getenv('MARIE_BOX_TIMEOUT', '60'))
        ),
        single_session=single_session,
        scheduled=scheduled,
        plugin=plugin,
        approved_profiles=approved,
    )


def self_hosted_app() -> Starlette:
    """Start one process for each attempt admitted by the Marie scheduler."""
    return _configured_app(single_session=False)


def agentcore_app() -> Starlette:
    """Admit one invocation in the dedicated AgentCore session."""
    return _configured_app(single_session=True)


# Source checkouts previously served self-hosted deployments with service:app.
app = self_hosted_app


def scheduled_agentcore_app() -> Starlette:
    """Use a dedicated single-use session for a scheduled standalone application."""
    return _configured_app(single_session=True, scheduled=True)


def mixed_agentcore_app() -> Starlette:
    """Serve an application or a signed action, once per scheduled session."""
    from .aws_action import invoke_action

    return _configured_app(single_session=True, scheduled=True, plugin=invoke_action)
