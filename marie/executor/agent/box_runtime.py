"""Invoke a Box workload through AWS AgentCore Runtime."""

from __future__ import annotations

import asyncio
from contextlib import closing
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from botocore.client import BaseClient


from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES, result_text
from marie.executor.agent.config import AgentCoreBox


def agentcore_client(config: AgentCoreBox, timeout: float) -> BaseClient:
    """Build a runtime client with one SDK attempt and finite socket deadlines."""
    import boto3
    from botocore.config import Config

    return boto3.session.Session().client(
        'bedrock-agentcore',
        region_name=config.runtime_arn.split(':')[3],
        config=Config(
            connect_timeout=5,
            read_timeout=timeout,
            retries={'total_max_attempts': 1},
        ),
    )


def invoke_agentcore(client: BaseClient, target: dict, payload: bytes) -> bytes:
    """Read one bounded JSON response for the requested AgentCore session."""
    reply = client.invoke_agent_runtime(
        **target,
        contentType='application/json',
        accept='application/json',
        payload=payload,
    )
    with closing(reply['response']) as stream:
        session = target['runtimeSessionId']
        if (
            reply['statusCode'] != 200
            or reply.get('runtimeSessionId', session) != session
        ):
            raise ValueError('Unexpected AgentCore response')
        body = stream.read(MAX_WIRE_BYTES + 1)
        if len(body) > MAX_WIRE_BYTES:
            raise ValueError('Oversized AgentCore response')
        return body


class AgentCoreRuntime:
    def __init__(self, config: AgentCoreBox, timeout: float) -> None:
        self.config = config
        self.timeout = timeout

    def _client(self) -> BaseClient:
        return agentcore_client(self.config, self.timeout)

    async def invoke(self, session_id: str, payload: bytes) -> str:
        from botocore.exceptions import ClientError

        client = await asyncio.to_thread(self._client)
        target = {
            'agentRuntimeArn': self.config.runtime_arn,
            'qualifier': self.config.qualifier,
            'runtimeSessionId': session_id,
        }

        def invoke() -> str:
            return result_text(invoke_agentcore(client, target, payload))

        async def stop() -> None:
            for delay in (0.1, 0.4, 1.0, None):
                try:
                    await asyncio.to_thread(client.stop_runtime_session, **target)
                    return
                except ClientError as error:
                    code = error.response['Error']['Code']
                    if code == 'ResourceNotFoundException':
                        return
                    if code != 'RetryableConflictException' or delay is None:
                        raise
                    await asyncio.sleep(delay)

        call = asyncio.create_task(asyncio.to_thread(invoke))
        try:
            return await asyncio.shield(call)
        finally:
            try:
                if not call.done():
                    # Stop promptly, then close the race with a still-starting invocation.
                    try:
                        await stop()
                    finally:
                        await asyncio.gather(call, return_exceptions=True)
                        await stop()
                else:
                    await stop()
            finally:
                client.close()
