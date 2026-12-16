"""Host side of the development Firecracker guest's model relay."""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx

from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES, decode_json, model_name


@dataclass(frozen=True)
class LocalModel:
    port: int

    @classmethod
    def from_base_url(cls, base_url: str | None) -> LocalModel:
        """Restrict the worker's configured inference endpoint to host loopback."""
        message = 'Local Firecracker requires backend_config.base_url on HTTP loopback with path /v1'
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError(message)
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL as exc:
            raise ValueError(message) from exc
        if (
            url.scheme != 'http'
            or url.host not in {'localhost', '127.0.0.1'}
            or url.raw_path not in {b'/v1', b'/v1/'}
            or url.userinfo
            or url.fragment
            or (url.port is not None and not 1 <= url.port <= 65535)
        ):
            raise ValueError(message)
        return cls(url.port or 80)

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
