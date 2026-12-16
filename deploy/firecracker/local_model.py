"""Host side of the development Firecracker guest's model relay."""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx

from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES, decode_json, model_name


@dataclass(frozen=True)
class LocalModel:
    port: int
    model: str
    alias: str | None = None

    def __post_init__(self) -> None:
        if type(self.port) is not int or not 0 < self.port <= 65535:
            raise ValueError('Expected a local inference port')
        model_name(self.model)
        if self.alias is not None:
            model_name(self.alias)

    async def __call__(self, selected: str, body: bytes) -> bytes:
        # The worker bounds the entire exchange by the remaining attempt deadline.
        async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
            return await self.complete(client, selected, body)

    async def complete(
        self, client: httpx.AsyncClient, selected: str, body: bytes
    ) -> bytes:
        """Use the host-selected loopback server and the admitted model only."""
        data = decode_json(body)
        if (
            not isinstance(data, dict)
            or data.keys()
            - {
                'messages',
                'model',
                'stream',
                'temperature',
                'top_p',
                'max_tokens',
                'tools',
                'tool_choice',
                'response_format',
            }
            or data.get('model') != model_name(selected)
            or selected not in (self.model, self.alias)
            or data.get('stream', False) is not False
            or not isinstance(data.get('messages'), list)
            or not data['messages']
        ):
            raise ValueError('Invalid local model request')
        for message in data['messages']:
            if not isinstance(message, dict) or message.keys() - {
                'role',
                'content',
                'tool_calls',
                'tool_call_id',
                'name',
            }:
                raise ValueError('Invalid local model message')
            content = message.get('content')
            if content is None or isinstance(content, str):
                continue
            if not isinstance(content, list) or any(
                not isinstance(part, dict)
                or set(part) != {'type', 'text'}
                or part['type'] != 'text'
                or not isinstance(part['text'], str)
                for part in content
            ):
                raise ValueError('Only text messages are supported')
        data['model'] = self.model
        async with client.stream(
            'POST',
            f'http://127.0.0.1:{self.port}/v1/chat/completions',
            json=data,
            follow_redirects=False,
            headers={'Accept-Encoding': 'identity'},
        ) as response:
            response.raise_for_status()
            result = bytearray()
            async for chunk in response.aiter_bytes():
                if len(result) + len(chunk) > MAX_WIRE_BYTES:
                    raise ValueError('Local inference response exceeds the wire limit')
                result.extend(chunk)
        parsed = decode_json(bytes(result))
        if not isinstance(parsed, dict) or not parsed.get('choices'):
            raise ValueError('Missing local model completion')
        # Only public assistant content belongs in the saved session.
        for choice in parsed['choices']:
            message = choice['message']
            choice['message'] = {
                k: message[k] for k in ('role', 'content', 'tool_calls') if k in message
            }
        parsed['model'] = selected
        return json.dumps(parsed, ensure_ascii=False, allow_nan=False).encode()
