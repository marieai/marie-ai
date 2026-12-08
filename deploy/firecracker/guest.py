"""One native Strands invocation over the VM's private virtio-vsock channel."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
from collections.abc import Awaitable, Callable
from uuid import uuid4

import httpx
from marie.agent import Agent
from openai import AsyncOpenAI
from strands.models.openai import OpenAIModel

from .transport import Channel, ProtocolError


class GuestBroker(httpx.AsyncBaseTransport):
    """Carry correlated requests over the private attempt channel."""

    def __init__(self, channel: Channel) -> None:
        self.channel = channel
        self.lock = threading.Lock()

    def call(self, kind: str, payload: dict) -> dict:
        request_id = uuid4().hex
        with self.lock:
            self.channel.send(f'{kind}_request', request_id, payload)
            reply, correlation, result = self.channel.receive()
        if reply != f'{kind}_result' or correlation != request_id:
            raise ProtocolError('unexpected broker response')
        return result

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != 'POST' or request.url.path != '/v1/chat/completions':
            raise ProtocolError('unsupported provider operation')
        result = await asyncio.to_thread(
            self.call, 'model', json.loads(await request.aread())
        )
        return httpx.Response(200, json=result['completion'])


async def run(channel: Channel) -> None:
    """Run a single text-only agent with the deployment's brokered model."""
    channel.send('ready', 'boot', {'protocol': 1, 'capability': 'text'})
    kind, ident, payload = channel.receive()
    if (kind, ident) != ('start', 'turn') or set(payload) != {
        'model',
        'system_message',
        'task',
    }:
        raise ProtocolError('expected text turn')
    async with AsyncOpenAI(
        api_key='guest-placeholder',
        base_url='http://localhost/v1',
        max_retries=0,
        http_client=httpx.AsyncClient(transport=GuestBroker(channel), trust_env=False),
    ) as client:
        model = OpenAIModel(model_id=payload['model'], client=client, stream=False)
        async with Agent(
            model=model,
            callback_handler=None,
            retry_strategy=None,
            system_prompt=payload['system_message'],
        ) as agent:
            result = await agent.invoke_async(payload['task'], limits={'turns': 1})
            if result.stop_reason not in {'end_turn', 'stop_sequence'}:
                raise ProtocolError('incomplete text turn')
            channel.send('terminal', 'turn', {'text': str(result).removesuffix('\n')})


def main(turn: Callable[[Channel], Awaitable[None]] = run) -> None:
    with socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as server:
        server.bind((socket.VMADDR_CID_ANY, 5000))
        server.listen(1)
        connection, _ = server.accept()
        with connection:
            channel = Channel(connection)
            try:
                asyncio.run(turn(channel))
            except Exception:
                # Never place document content or an SDK exception on the wire or console.
                channel.send('error', 'turn', {'code': 'guest_turn_failed'})


if __name__ == '__main__':
    main()
