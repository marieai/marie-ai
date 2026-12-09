"""Host broker for stateless scheduled text tasks in a deployment-pinned microVM."""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
from contextlib import AbstractContextManager
from typing import Any
from uuid import UUID

import httpx

from deploy.firecracker.profile import load_profile
from deploy.firecracker.transport import Channel, ProtocolError
from marie.executor.agent.config import FirecrackerConfig

MAX_TEXT_BYTES = 64 * 1024


async def _release_lease(
    lease: AbstractContextManager[socket.socket], acquiring: asyncio.Task[socket.socket]
) -> None:
    conn = await acquiring
    try:
        conn.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    await asyncio.to_thread(lease.__exit__, None, None, None)


async def release_lease(
    lease: AbstractContextManager[socket.socket], acquiring: asyncio.Task[socket.socket]
) -> None:
    """Await acquisition and positive teardown despite repeated caller cancellation."""
    cleanup = asyncio.create_task(_release_lease(lease, acquiring))
    cancelled = False
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            cancelled = True
    cleanup.result()
    if cancelled:
        raise asyncio.CancelledError


def bounded_text(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value.encode()) > MAX_TEXT_BYTES
    ):
        raise ValueError('Firecracker requires nonempty text of at most 64 KiB')
    return value


class FirecrackerExecution:
    """Use only the signed model endpoint and a root-authenticated local supervisor."""

    def __init__(
        self, config: FirecrackerConfig, api_key: str | None, temperature: float | None
    ) -> None:
        self.config = config
        self.profile = load_profile(
            config.profile_dir,
            config.profile_digest,
            config.profile_public_key,
            verify_assets=False,
        )
        self.api_key = api_key
        self.temperature = temperature

    async def execute(
        self, task: str, system_message: str, parameters: dict, *, submitted_task: str
    ) -> str:
        from deploy.firecracker.supervisor import SupervisorClient

        task, system_message = bounded_text(task), bounded_text(system_message)
        job = parameters.get('job_id')
        attempt = parameters.get('run_attempt_id')
        if (
            not isinstance(job, str)
            or not isinstance(attempt, str)
            or not parameters.get('run_owner')
        ):
            raise ValueError(
                'Firecracker requires a scheduler job, run owner and run attempt'
            )
        UUID(job)
        UUID(attempt)
        if parameters.get('node_task_id', job) != job:
            raise ValueError('Firecracker node_task_id must match job_id')
        runner = SupervisorClient(
            self.config.supervisor_socket,
            job,
            attempt,
            self.config.profile_digest,
            run_owner=parameters['run_owner'],
            task_digest=hashlib.sha256(submitted_task.encode()).hexdigest(),
        )
        lease = runner.open(self.config.timeout_seconds)
        acquiring = asyncio.create_task(asyncio.to_thread(lease.__enter__))
        try:
            async with asyncio.timeout(self.config.timeout_seconds):
                conn = await asyncio.shield(acquiring)
                return await self.turn(Channel(conn), task, system_message)
        finally:
            await release_lease(lease, acquiring)

    async def turn(self, channel: Channel, task: str, system_message: str) -> str:
        if await asyncio.to_thread(channel.receive) != (
            'ready',
            'boot',
            {'protocol': 1, 'capability': 'text'},
        ):
            raise ProtocolError('Unexpected Firecracker guest profile')
        model = self.profile['model']
        await asyncio.to_thread(
            channel.send,
            'start',
            'turn',
            {'model': model, 'system_message': system_message, 'task': task},
        )
        event, ident, body = await asyncio.to_thread(channel.receive)
        if event != 'model_request' or ident in {'turn', 'boot'}:
            raise ProtocolError('Expected one model request')
        messages = body.get('messages')
        if (
            set(body) - {'model', 'messages', 'stream', 'stream_options', 'tools'}
            or body.get('model') != model
            or body.get('tools')
            or body.get('stream')
            or not isinstance(messages, list)
            or len(messages) != 2
            or [m.get('role') if isinstance(m, dict) else None for m in messages]
            != ['system', 'user']
        ):
            raise ProtocolError('Invalid text model request')
        # Accept only the exact text for this turn, never guest-selected provider parameters.
        for message, expected in zip(messages, (system_message, task)):
            if set(message) != {'role', 'content'} or message['content'] not in (
                expected,
                [{'type': 'text', 'text': expected}],
            ):
                raise ProtocolError('Unexpected text model content')
        request = {
            'model': model,
            'messages': messages,
            'stream': False,
            'max_tokens': self.config.max_tokens,
        }
        if self.temperature is not None:
            request['temperature'] = self.temperature
        headers = {'Authorization': f'Bearer {self.api_key}'} if self.api_key else {}
        async with httpx.AsyncClient(
            trust_env=False, timeout=self.config.timeout_seconds
        ) as client:
            async with client.stream(
                'POST', self.profile['model_url'], json=request, headers=headers
            ) as response:
                if response.status_code != 200:
                    raise RuntimeError(
                        f'Firecracker model returned HTTP {response.status_code}'
                    )
                buf = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=16384):
                    buf.extend(chunk)
                    if len(buf) > 256 * 1024:
                        raise ProtocolError('Oversized model response')
        completion = json.loads(buf)
        await asyncio.to_thread(
            channel.send, 'model_result', ident, {'completion': completion}
        )
        event, ident, output = await asyncio.to_thread(channel.receive)
        if (event, ident) != ('terminal', 'turn') or set(output) != {'text'}:
            raise ProtocolError('Expected completed Firecracker text turn')
        return bounded_text(output['text'])
