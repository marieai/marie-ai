"""Host-side execution of the document-bound Strands invoice profile."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
from botocore.exceptions import BotoCoreError, ClientError
from cryptography.exceptions import InvalidTag

from marie.executor.agent.invoice_checkpoint import (
    SLOT,
    TOOL,
    ReviewCheckpoint,
    canonical,
)
from marie.executor.agent.invoice_inputs import InvoiceInputs
from marie.scheduler.repository.agent_reviews import (
    AgentReviewRepository,
    ReviewConflict,
    ReviewNotFound,
)


async def invoice_completion(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    body: dict,
    charge: Callable[[int], Awaitable[None]],
) -> dict:
    """Forward one text-only chat request to the deployment's fixed model."""
    allowed = {
        'model',
        'messages',
        'tools',
        'tool_choice',
        'stream',
        'stream_options',
        'temperature',
        'max_tokens',
        'parallel_tool_calls',
    }
    if (
        set(body) - allowed
        or body.get('model') != model
        or not isinstance(body.get('messages'), list)
    ):
        raise ValueError('Unsupported invoice model request')
    messages = body['messages']
    for message in messages:
        if not isinstance(message, dict) or set(message) - {
            'role',
            'content',
            'tool_calls',
            'tool_call_id',
            'name',
        }:
            raise ValueError('Unsupported message')
        role = message.get('role')
        if role not in ('system', 'user', 'assistant', 'tool'):
            raise ValueError('Unsupported message role')
        calls = message.get('tool_calls', [])
        if (
            not isinstance(calls, list)
            or len(calls) > 1
            or (calls and role != 'assistant')
        ):
            raise ValueError('Invalid invoice model tool calls')
        for call in calls:
            if (
                not isinstance(call, dict)
                or set(call) != {'type', 'id', 'function'}
                or call['type'] != 'function'
                or not isinstance(call['id'], str)
                or not isinstance(call['function'], dict)
                or set(call['function']) != {'name', 'arguments'}
                or call['function']['name'] != TOOL
                or not isinstance(call['function']['arguments'], str)
            ):
                raise ValueError('Invalid invoice model tool call')
        if role == 'tool' and not isinstance(message.get('tool_call_id'), str):
            raise ValueError('Missing tool call identity')
        content = message.get('content')
        if (
            content is not None
            and not isinstance(content, str)
            and not (
                isinstance(content, list)
                and all(
                    isinstance(b, dict)
                    and set(b) == {'type', 'text'}
                    and b['type'] == 'text'
                    and isinstance(b['text'], str)
                    for b in content
                )
            )
        ):
            raise ValueError('Only text content is supported')
    tools = body.get('tools', [])
    if (
        not isinstance(tools, list)
        or len(tools) > 1
        or any(
            not isinstance(t, dict)
            or t.get('type') != 'function'
            or not isinstance(t.get('function'), dict)
            or t['function'].get('name') != TOOL
            for t in tools
        )
    ):
        raise ValueError('Unsupported invoice tool')
    request = {
        'model': model,
        'messages': messages,
        'max_tokens': 4608,
        'stream': False,
    }
    if tools:
        request['tools'] = [
            {
                'type': 'function',
                'function': {
                    'name': TOOL,
                    'description': 'Publish the proposed note in the reviewed invoice slot.',
                    'parameters': {
                        'type': 'object',
                        'properties': {'note': {'type': 'string'}},
                        'required': ['note'],
                        'additionalProperties': False,
                    },
                },
            }
        ]
    encoded = canonical(request)
    if len(encoded) > 128 * 1024 or not 0 < len(messages) <= 16:
        raise ValueError('Invoice model request exceeds its limit')
    await charge(len(encoded) + request['max_tokens'] + 256)
    async with client.stream(
        'POST', url, json=request, follow_redirects=False
    ) as response:
        if response.status_code != 200:
            raise RuntimeError(f'Invoice provider returned HTTP {response.status_code}')
        buf = bytearray()
        async for chunk in response.aiter_bytes(chunk_size=32 * 1024):
            buf.extend(chunk)
            if len(buf) > 256 * 1024:
                raise RuntimeError('Oversized model response')
    try:
        result = json.loads(buf)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise RuntimeError('Invalid upstream model response') from exc
    if not isinstance(result, dict) or not result.get('choices'):
        raise RuntimeError('Invalid invoice completion')
    return result


class InvoiceRuntime:
    """Run one claimed DAG segment and acknowledge cleanup after the guest exits."""

    def __init__(
        self,
        *,
        repository: AgentReviewRepository,
        runner: Any,
        inputs: InvoiceInputs,
        checkpoints: ReviewCheckpoint,
        client: httpx.AsyncClient,
        model_url: str,
        model: str,
        profile: str,
        node: str,
        queue: str,
        tenant: str,
    ) -> None:
        self.repo, self.runner, self.inputs = repository, runner, inputs
        self.codec, self.client, self.model_url = checkpoints, client, model_url
        self.model, self.profile, self.node, self.queue, self.tenant = (
            model,
            profile,
            node,
            queue,
            tenant,
        )

    async def execute(self, job_id: str) -> dict:
        clock = asyncio.get_running_loop().time
        requested_at = clock()
        claim = await self.repo.claim(
            job_id,
            queue=self.queue,
            node_id=self.node,
            image_digest=self.profile,
            tenant_id=self.tenant,
            checkpoint_key_ids=self.codec.key_ids,
        )
        if claim is None:
            return {'state': 'unclaimed'}
        owner = (job_id, claim['attempt_id'], self.node)
        cleaned = threading.Event()
        cleaned.set()  # Before launch there are no node resources to reap.
        deadline = requested_at + claim['segment_seconds_remaining']
        try:
            if (
                str(claim['tenant_id']) != self.tenant
                or claim['image_digest'] != self.profile
            ):
                raise ValueError('Invoice claim conflicts with worker deployment')
            async with asyncio.timeout_at(deadline):
                with TemporaryDirectory(prefix='marie-invoice-') as staging:
                    # Wait for staging to finish before deleting its private directory.
                    staged = asyncio.create_task(
                        asyncio.to_thread(self.inputs.stage, claim, Path(staging))
                    )
                    try:
                        image = await asyncio.shield(staged)
                    finally:
                        await staged
                    remaining = deadline - clock()
                    if remaining <= 0:
                        raise TimeoutError('Invoice segment expired before boot')
                    return await self._run_guest(claim, image, remaining, cleaned)
        except (ReviewConflict, ReviewNotFound):
            if await self.repo.validate_attempt(*owner, image_digest=self.profile):
                return {'state': await self.repo.finish(*owner, policy_failure=True)}
            return {'state': await self.repo.reconcile(job_id)}
        except (ValueError, KeyError, TypeError, InvalidTag):
            disposition = await self.repo.finish(*owner, policy_failure=True)
            return {'state': disposition}
        except (
            OSError,
            RuntimeError,
            EOFError,
            httpx.HTTPError,
            BotoCoreError,
            ClientError,
            subprocess.SubprocessError,
        ):
            state = await self.repo.fail(*owner)
            return {'state': state}
        except asyncio.CancelledError:
            await self.repo.fail(*owner)
            raise
        finally:
            if cleaned.is_set():
                await self.repo.acknowledge_cleanup(claim['attempt_id'], self.node)

    async def _run_guest(
        self, claim: dict, image: Path, remaining: float, cleaned: threading.Event
    ) -> dict:
        from deploy.firecracker.transport import Channel

        loop = asyncio.get_running_loop()
        connected = loop.create_future()
        release = threading.Event()

        runner = self.runner(str(claim['job_id']), str(claim['attempt_id']))
        cleaned.clear()

        def own_guest() -> None:
            try:
                with runner.open(remaining, input_image=image) as sock:
                    loop.call_soon_threadsafe(connected.set_result, sock)
                    release.wait(remaining)
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                cleaned.set()
            except Exception as error:
                if not connected.done():
                    loop.call_soon_threadsafe(connected.set_exception, error)
                raise

        vm = asyncio.create_task(asyncio.to_thread(own_guest))
        try:
            channel = Channel(await asyncio.shield(connected))
            return await self.turn(channel, claim)
        finally:
            release.set()
            # Reaching here does not imply that the VMM is gone. Only the node
            # supervisor's successful exit from its context acknowledges teardown.
            await asyncio.shield(vm)

    async def turn(self, channel: Any, claim: dict) -> dict:
        owner = (str(claim['job_id']), str(claim['attempt_id']), self.node)
        aad = (str(claim['tenant_id']), owner[0], claim['input_digest'], self.profile)
        if await asyncio.to_thread(channel.receive) != (
            'ready',
            'boot',
            {'protocol': 1},
        ):
            raise ValueError('Invalid invoice guest handshake')
        payload = {'model': self.model}
        approved = claim.get('decision') in (True, 'approve', 'approved')
        if claim.get('checkpoint') is not None:
            snapshot = self.codec.restore(
                bytes(claim['checkpoint']),
                *aad,
                generation=claim['generation'],
                binding=(
                    claim['checkpoint_digest'],
                    claim['interrupt_id'],
                    claim['tool_use_id'],
                    claim['note'],
                ),
            )
            kind = 'resume'
            payload.update(
                snapshot=snapshot, interrupt_id=claim['interrupt_id'], approved=approved
            )
        else:
            kind = 'start'
            payload.update(
                durable=True,
                task='Propose one invoice review note stating the invoice identifier and total.',
            )
        await asyncio.to_thread(channel.send, kind, 'turn', payload)
        seen: set[str] = set()
        while len(seen) < 12:
            event, request_id, body = await asyncio.to_thread(channel.receive)
            if event == 'terminal' and request_id == 'turn':
                text = body.get('text')
                if (
                    not isinstance(text, str)
                    or len(text.encode()) > 8192
                    or '\0' in text
                ):
                    raise ValueError('Invalid invoice agent response')
                disposition = await self.repo.finish(*owner, agent_text=text)
                return {'state': disposition, 'agent_text': text}
            if event == 'suspended' and request_id == 'turn' and kind == 'start':
                p = self.codec.freeze(
                    body['snapshot'],
                    tenant=aad[0],
                    job=aad[1],
                    input_digest=aad[2],
                    profile=aad[3],
                )
                if (
                    body.get('interrupt_id'),
                    body.get('tool_use_id'),
                    body.get('name'),
                    body.get('arguments'),
                ) != (p.interrupt_id, p.tool_use_id, TOOL, {'note': p.note}):
                    raise ValueError('Invoice proposal does not match checkpoint')
                review = await self.repo.suspend(
                    *owner,
                    checkpoint=p.checkpoint,
                    checkpoint_digest=p.checkpoint_digest,
                    note=p.note,
                    proposal_digest=p.proposal_digest,
                    destination=SLOT,
                    tool_use_id=p.tool_use_id,
                    interrupt_id=p.interrupt_id,
                )
                return {'state': 'waiting_review', 'review_id': str(review)}
            if request_id in seen or request_id in {'turn', 'boot'}:
                raise ValueError('Invalid invoice guest transition')
            seen.add(request_id)
            if event == 'model_request':

                async def charge(tokens: int) -> None:
                    await self.repo.reserve_model_tokens(*owner, tokens=tokens)

                reply = {
                    'completion': await invoice_completion(
                        self.client, self.model_url, self.model, body, charge
                    )
                }
                result_kind = 'model_result'
            elif event == 'tool_request' and kind == 'resume' and approved:
                args = body.get('arguments')
                if (
                    body.get('name') != TOOL
                    or not isinstance(args, dict)
                    or set(args) != {'note'}
                    or body.get('tool_use_id') != claim['tool_use_id']
                ):
                    raise ValueError('Invalid reviewed invoice operation')
                receipt = await self.repo.publish(
                    *owner,
                    proposal_digest=claim['proposal_digest'],
                    tool_use_id=claim['tool_use_id'],
                    note=args['note'],
                )
                reply = {'approved': True, 'result': str(receipt['receipt_id'])}
                result_kind = 'tool_result'
            else:
                raise ValueError('Unexpected invoice guest operation')
            await asyncio.to_thread(channel.send, result_kind, request_id, reply)
        raise ValueError('Invoice guest exceeded frame limit')

    async def consume(self, consumer_job_id: str) -> dict:
        return await self.repo.consume_by_job(
            consumer_job_id, queue=self.queue, tenant_id=self.tenant
        )
