"""One AgentCore SDK invocation per scheduled attempt, with stop-only recovery."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from threading import Event
from typing import TYPE_CHECKING
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError

from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES, invocation, result_text
from marie.executor.agent.box_runtime import agentcore_client, invoke_agentcore
from marie.executor.agent.sandbox_contracts import (
    AgentCoreProfile,
    ApplicationProfile,
    AttemptDeployment,
    Claim,
)
from marie.executor.agent.sandbox_provider import Allocation, Observation, ToolDispatch

if TYPE_CHECKING:
    from botocore.client import BaseClient

# Never queue stops behind blocked SDK reads. Each call also has a socket timeout.
_INVOKES = ThreadPoolExecutor(max_workers=8, thread_name_prefix='agentcore-invoke')
_STOPS = ThreadPoolExecutor(max_workers=4, thread_name_prefix='agentcore-stop')


class _NotSent(TimeoutError):
    pass


class AgentCoreProvider:
    def __init__(
        self,
        deployment: AttemptDeployment,
        *,
        client: BaseClient | None = None,
    ) -> None:
        if not isinstance(deployment, AttemptDeployment) or not isinstance(
            deployment.runtime, AgentCoreProfile
        ):
            raise ValueError('Expected AgentCore deployment')
        self.runtime = deployment.runtime
        self.deployment = deployment
        self.client = client
        self._pending: dict[str, asyncio.Task] = {}

    async def available(self) -> bool:
        return True

    def _intent(self, item: Allocation) -> dict:
        if (
            item.binding.runtime != self.runtime
            or self.deployment.image_digest != item.binding.image_digest
            or Claim.bind(item.claim.claim_input, item.binding) != item.claim
        ):
            raise ValueError('Unexpected AgentCore target')
        return dict(
            aws_arn=self.runtime.runtime_arn,
            aws_qualifier=self.runtime.qualifier,
            aws_session=str(item.claim.handle.attempt_id),
            release_digest=item.binding.image_digest,
            invoke_deadline=item.deadline.astimezone(UTC).isoformat(),
            max_lifetime=self.runtime.max_lifetime_seconds,
        )

    async def start(self, allocation: Allocation) -> None:
        if allocation.binding.target not in self.deployment.bindings:
            raise ValueError('Unexpected AgentCore binding')
        if allocation.deadline <= datetime.now(UTC) or allocation.provider_data.get(
            'invoke_started'
        ):
            raise ValueError('Stale AgentCore attempt')
        await allocation.remember(self._intent(allocation))

    def _target(self, item: Allocation) -> dict:
        intent = self._intent(item)
        if any(item.provider_data.get(k) != v for k, v in intent.items()):
            raise ValueError('Missing or inconsistent AgentCore intent')
        return dict(
            agentRuntimeArn=self.runtime.runtime_arn,
            qualifier=self.runtime.qualifier,
            runtimeSessionId=intent['aws_session'],
        )

    def _invoke(
        self, item: Allocation, target: dict, payload: bytes, cancelled: Event
    ) -> bytes:
        seconds = (item.deadline - datetime.now(UTC)).total_seconds()
        if seconds <= 0:
            raise _NotSent
        client = self.client or agentcore_client(self.runtime, seconds)
        try:
            if cancelled.is_set() or item.deadline <= datetime.now(UTC):
                raise _NotSent
            return invoke_agentcore(client, target, payload)
        finally:
            if self.client is None:
                client.close()

    async def _run(
        self, item: Allocation, target: dict, payload: bytes, cancelled: Event
    ) -> bytes:
        try:
            body = await asyncio.get_running_loop().run_in_executor(
                _INVOKES, self._invoke, item, target, payload, cancelled
            )
        except _NotSent:
            await item.remember({'settled': True})
            raise
        except ClientError as exc:
            if exc.response['Error']['Code'] in (
                'ThrottlingException',
                'AccessDeniedException',
                'ValidationException',
            ):
                await item.remember({'settled': True})
            raise
        await item.remember({'settled': True})
        if isinstance(item.binding.target, ApplicationProfile):
            result_text(body)
        return body

    async def invoke(
        self,
        allocation: Allocation,
        payload: bytes,
        *,
        tool_dispatch: ToolDispatch | None = None,
    ) -> bytes:
        if tool_dispatch is not None:
            raise ValueError('This provider does not support repository tools')
        if isinstance(allocation.binding.target, ApplicationProfile):
            return await self._once(allocation, payload)
        self._target(allocation)
        if (
            allocation.binding.target not in self.deployment.bindings
            or allocation.provider_data.get('invoke_started')
        ):
            raise ValueError('Unapproved AgentCore plugin')
        bucket = os.environ['MARIE_SANDBOX_ARTIFACT_BUCKET']
        client = await asyncio.to_thread(_s3, self.runtime.runtime_arn.split(':')[3])
        with closing(client):
            envelope, version = await asyncio.to_thread(
                _stage, allocation, payload, client, bucket
            )
            await allocation.remember({'s3_input_version': version})
            response = await self._once(allocation, envelope)
            body, version = await asyncio.to_thread(
                _fetch, allocation, payload, response, client, bucket
            )
            await allocation.remember({'s3_output_version': version})
            return body

    async def _once(self, allocation: Allocation, payload: bytes) -> bytes:
        target = self._target(allocation)
        session = target['runtimeSessionId']
        if (
            allocation.binding.target not in self.deployment.bindings
            or session in self._pending
            or allocation.provider_data.get('invoke_started')
            or allocation.deadline <= datetime.now(UTC)
        ):
            raise ValueError('AgentCore attempt is not launchable')
        if isinstance(allocation.binding.target, ApplicationProfile):
            request = invocation(
                payload, max_input_bytes=allocation.binding.max_input_bytes
            )
            if request['workload'] != allocation.binding.target.workload:
                raise ValueError('Unapproved AgentCore workload')
        if len(payload) > MAX_WIRE_BYTES:
            raise ValueError('Oversized AgentCore request')
        self._pending[session] = asyncio.current_task()
        try:
            await allocation.remember({'invoke_started': True})
        finally:
            self._pending.pop(session, None)
        cancelled = Event()
        task = asyncio.create_task(self._run(allocation, target, payload, cancelled))
        self._pending[session] = task
        try:
            async with asyncio.timeout(
                (allocation.deadline - datetime.now(UTC)).total_seconds()
            ):
                return await asyncio.shield(task)
        except (TimeoutError, asyncio.CancelledError):
            cancelled.set()

            # Cancellation of the waiter cannot stop the SDK thread. Stop twice,
            # retaining a strong task reference until the late response settles.
            async def drain() -> None:
                try:
                    await self.dispose(allocation)
                finally:
                    await asyncio.gather(task, return_exceptions=True)
                    await self.dispose(allocation)

            cleanup = asyncio.create_task(drain())
            self._pending[session] = cleanup
            cleanup.add_done_callback(lambda _: self._pending.pop(session, None))
            raise
        finally:
            if self._pending.get(session) is task:
                self._pending.pop(session, None)

    async def inspect(self, allocation: Allocation) -> Observation:
        if not allocation.provider_data.get('invoke_started'):
            return Observation.ABSENT
        if str(allocation.claim.handle.attempt_id) in self._pending:
            return Observation.STARTING
        return Observation.UNKNOWN

    def _stop(self, target: dict) -> bool:
        client = self.client or agentcore_client(self.runtime, 5)
        try:
            reply = client.stop_runtime_session(**target)
            return (
                reply.get('statusCode') == 200
                and reply.get('runtimeSessionId') == target['runtimeSessionId']
            )
        finally:
            if self.client is None:
                client.close()

    async def dispose(self, allocation: Allocation) -> Observation:
        data = allocation.provider_data
        if not data.get('invoke_started'):
            return Observation.DISPOSED
        target = self._target(allocation)
        # Snapshot before stop. A response arriving during stop requires a new stop.
        settled = data.get('settled') is True
        expired = datetime.now(UTC) >= allocation.deadline + timedelta(
            seconds=data['max_lifetime']
        )
        for delay in (0.1, 0.4, None):
            try:
                stopped = await asyncio.get_running_loop().run_in_executor(
                    _STOPS, self._stop, target
                )
            except ClientError as exc:
                code = exc.response['Error']['Code']
                if code == 'ResourceNotFoundException':
                    stopped = True
                elif (
                    code in ('ThrottlingException', 'RetryableConflictException')
                    and delay is not None
                ):
                    await asyncio.sleep(delay)
                    continue
                else:
                    return Observation.UNKNOWN
            except (BotoCoreError, OSError):
                return Observation.UNKNOWN
            if stopped and (settled or expired):
                return Observation.DISPOSED
            return Observation.UNKNOWN
        return Observation.UNKNOWN


def _version(value: str) -> str:
    if (
        not isinstance(value, str)
        or value == 'null'
        or not re.fullmatch(r'[A-Za-z0-9_.+/=-]{1,1024}', value)
    ):
        raise ValueError('Versioned S3 storage required')
    return value


def _stage(
    item: Allocation, payload: bytes, client: BaseClient, bucket: str
) -> tuple[bytes, str]:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from deploy.marie_sandbox.aws_action import DOMAIN, _canonical
    from marie.plugins.sandbox_artifacts import PluginRequest

    req = PluginRequest.model_validate_json(payload)
    grant = req.grant
    doc = base64.b64decode(req.document, validate=True)
    if (
        grant.bindingDigest != item.binding.digest
        or grant.attemptId != str(item.claim.handle.attempt_id)
        or grant.organizationId != str(item.binding.organization_id)
        or str(UUID(grant.requestId)) != grant.requestId
        or grant.outputId
        != f'{grant.organizationId}/{grant.attemptId}/{grant.requestId}'
        or len(doc) > item.binding.max_input_bytes
        or hashlib.sha256(doc).hexdigest() != grant.inputDigest
    ):
        raise ValueError('Unapproved document')
    key = Ed25519PrivateKey.from_private_bytes(
        base64.b64decode(os.environ['MARIE_SANDBOX_PLUGIN_SIGNING_KEY'], validate=True)
    )
    source = dict(Bucket=bucket, Key='input/' + grant.outputId)
    dest = dict(Bucket=bucket, Key='output/' + grant.outputId, IfNoneMatch='*')
    if time.time() >= min(item.deadline.timestamp(), grant.expiresAt / 1000):
        raise TimeoutError
    version = _version(
        client.put_object(**source, Body=doc, IfNoneMatch='*')['VersionId']
    )
    ttl = math.floor(
        min(item.deadline.timestamp(), grant.expiresAt / 1000) - time.time()
    )
    if ttl <= 0:
        raise TimeoutError
    source['VersionId'] = version
    action = dict(
        binding=item.binding.model_dump(mode='json'),
        request={**req.model_dump(mode='json'), 'document': ''},
        inputVersion=version,
        download=client.generate_presigned_url(
            'get_object', Params=source, ExpiresIn=ttl
        ),
        upload=client.generate_presigned_url('put_object', Params=dest, ExpiresIn=ttl),
    )
    signature = key.sign(DOMAIN + _canonical(action))
    return _canonical(
        dict(action_v1=action, signature=base64.b64encode(signature).decode())
    ), version


def _fetch(
    item: Allocation, request: bytes, response: bytes, client: BaseClient, bucket: str
) -> tuple[bytes, str]:
    from deploy.marie_sandbox.plugin_handler import decode_object
    from marie.executor.agent.sandbox_artifacts import validate_plugin_response
    from marie.plugins.sandbox_artifacts import PluginRequest

    reply = decode_object(response, MAX_WIRE_BYTES)
    grant = PluginRequest.model_validate_json(request).grant
    if (
        reply.keys() != {'receipt', 'outputVersion'}
        or reply['receipt']['outputId'] != grant.outputId
    ):
        raise ValueError('Uncorrelated object receipt')
    version = _version(reply['outputVersion'])
    obj = client.get_object(
        Bucket=bucket, Key='output/' + grant.outputId, VersionId=version
    )
    with closing(obj['Body']) as stream:
        data = stream.read(item.binding.max_output_bytes + 1)
    if obj['VersionId'] != version or len(data) > item.binding.max_output_bytes:
        raise ValueError('Invalid object version or size')
    body = json.dumps(
        dict(receipt=reply['receipt'], data=base64.b64encode(data).decode())
    ).encode()
    validate_plugin_response(item.claim, item.binding, request, body)
    return body, version


def _s3(region: str) -> BaseClient:
    import boto3
    from botocore.config import Config

    return boto3.session.Session().client(
        's3',
        region_name=region,
        config=Config(
            signature_version='s3v4',
            connect_timeout=5,
            read_timeout=15,
            retries={'total_max_attempts': 1},
            request_checksum_calculation='when_required',
        ),
    )
