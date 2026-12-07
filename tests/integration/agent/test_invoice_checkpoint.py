import copy
import json
from unittest.mock import AsyncMock

import httpx
import pytest


def pending_snapshot():
    call = {
        'toolUseId': 't-1',
        'name': 'publish_invoice_note',
        'input': {'note': 'Total 25.00'},
    }
    assistant = {'role': 'assistant', 'content': [{'toolUse': call}]}
    pending = {
        'assistant_message': copy.deepcopy(assistant),
        'completed_tool_results': [],
    }
    return {
        'scope': 'agent',
        'schema_version': '1.0',
        'created_at': '2026-12-03T12:00:00Z',
        'app_data': {},
        'data': {
            'messages': [{'role': 'user', 'content': [{'text': 'invoice'}]}, assistant],
            'state': {},
            'model_state': {},
            'conversation_manager_state': {
                '__name__': 'SlidingWindowConversationManager'
            },
            'interrupt_state': {
                'activated': True,
                'context': {},
                'interrupts': {
                    'opaque': {
                        'id': 'opaque',
                        'name': 'strands:human-in-the-loop',
                        'reason': 'Display only',
                        'response': None,
                    }
                },
                'pending_tool_execution': pending,
            },
        },
    }


def test_checkpoint_validated_and_bound_to_job():
    from cryptography.exceptions import InvalidTag

    from marie.executor.agent.invoice_checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'x' * 32)
    snapshot = pending_snapshot()
    proposal = codec.freeze(
        snapshot, tenant='org', job='job1', input_digest='a' * 64, profile='b' * 64
    )
    assert proposal.note == 'Total 25.00'
    assert b'Total' not in proposal.checkpoint
    assert (
        codec.restore(proposal.checkpoint, 'org', 'job1', 'a' * 64, 'b' * 64)
        == snapshot
    )
    with pytest.raises(InvalidTag):
        codec.restore(proposal.checkpoint, 'org', 'job2', 'a' * 64, 'b' * 64)
    snap = pending_snapshot()
    snap['data']['messages'][-1]['content'][0]['toolUse']['input']['note'] = 'Changed'
    with pytest.raises(ValueError):
        codec.freeze(
            snap, tenant='org', job='job1', input_digest='a' * 64, profile='b' * 64
        )
    snap = pending_snapshot()
    snap['data']['model_state'] = {'endpoint': 'external'}
    with pytest.raises(ValueError):
        codec.freeze(
            snap, tenant='org', job='job1', input_digest='a' * 64, profile='b' * 64
        )


async def test_model_gateway_constrains_request_and_bills_before_sending():
    from marie.executor.agent.invoice_runtime import invoice_completion

    events = []

    async def charge(tokens):
        events.append(('charge', tokens))

    def handler(request):
        payload = json.loads(request.content)
        assert payload['model'] == 'pinned' and payload['max_tokens'] == 4608
        assert not payload['stream']
        events.append(('call', None))
        return httpx.Response(
            200, json={'choices': [{'message': {'role': 'assistant', 'content': 'OK'}}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        body = {
            'model': 'pinned',
            'messages': [{'role': 'user', 'content': 'Task'}],
            'stream': True,
        }
        result = await invoice_completion(
            client, 'https://model/v1/chat/completions', 'pinned', body, charge
        )
        assert result['choices']
        assert [kind for kind, _ in events] == ['charge', 'call']
        with pytest.raises(ValueError):
            await invoice_completion(
                client,
                'https://model/v1/chat/completions',
                'pinned',
                {**body, 'base_url': 'http://other'},
                charge,
            )
        with pytest.raises(ValueError):
            await invoice_completion(
                client,
                'https://model/v1/chat/completions',
                'pinned',
                {
                    **body,
                    'messages': [
                        {
                            'role': 'user',
                            'content': [
                                {
                                    'type': 'image_url',
                                    'image_url': {'url': 'http://other'},
                                }
                            ],
                        }
                    ],
                },
                charge,
            )


async def test_suspended_frame_must_match_pending_tool():
    import asyncio
    import socket

    from deploy.firecracker.transport import Channel
    from marie.executor.agent.invoice_checkpoint import ReviewCheckpoint
    from marie.executor.agent.invoice_runtime import InvoiceRuntime

    repo = AsyncMock()
    runtime = InvoiceRuntime(
        repository=repo,
        runner=None,
        inputs=None,
        checkpoints=ReviewCheckpoint(b'x' * 32),
        client=None,
        model_url='',
        model='pinned',
        profile='b' * 64,
        node='worker',
        queue='pilot',
        tenant='org',
    )
    claim = {
        'job_id': 'job',
        'attempt_id': 'attempt',
        'node_id': 'worker',
        'tenant_id': 'org',
        'input_digest': 'a' * 64,
        'checkpoint': None,
        'decision': None,
    }
    left, right = socket.socketpair()
    with left, right:
        host, guest = Channel(left), Channel(right)

        def send():
            guest.send('ready', 'boot', {'protocol': 1})
            assert guest.receive()[0] == 'start'
            guest.send(
                'suspended',
                'turn',
                {
                    'snapshot': pending_snapshot(),
                    'name': 'publish_invoice_note',
                    'arguments': {'note': 'unreviewed text'},
                    'tool_use_id': 't-1',
                    'interrupt_id': 'opaque',
                },
            )

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(asyncio.to_thread(send))
            with pytest.raises(ValueError, match='proposal'):
                await runtime.turn(host, claim)
    repo.suspend.assert_not_awaited()


def test_rotation_reads_old_key_only_while_it_is_in_keyring():
    from marie.executor.agent.invoice_checkpoint import ReviewCheckpoint

    previous = ReviewCheckpoint(b'1' * 32)
    frozen = previous.freeze(
        pending_snapshot(),
        tenant='org',
        job='job',
        input_digest='hash',
        profile='profile',
    )
    rotated = ReviewCheckpoint(b'2' * 32, previous_keys=[b'1' * 32])
    assert (
        rotated.restore(frozen.checkpoint, 'org', 'job', 'hash', 'profile')
        == pending_snapshot()
    )
    assert len(rotated.key_ids) == 2
    with pytest.raises(ValueError):
        ReviewCheckpoint(b'2' * 32).restore(
            frozen.checkpoint, 'org', 'job', 'hash', 'profile'
        )


@pytest.mark.parametrize(
    'invalid',
    [
        {'tools': [None]},
        {'messages': [{'role': 'system', 'content': {'url': 'x'}}]},
        {'messages': [{'role': 'assistant', 'tool_calls': [{'type': 'web_search'}]}]},
    ],
)
async def test_proxy_rejects_malformed_capabilities(invalid):
    from marie.executor.agent.invoice_runtime import invoice_completion

    charge = AsyncMock()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: pytest.fail("Unexpected model call"))
    ) as client:
        with pytest.raises(ValueError):
            await invoice_completion(
                client,
                'https://identity.invalid',
                'pinned',
                {
                    'model': 'pinned',
                    'messages': [{'role': 'user', 'content': 'text'}],
                    **invalid,
                },
                charge,
            )
    charge.assert_not_awaited()


def test_restored_checkpoint_matches_authorized_generation_and_call():
    from cryptography.exceptions import InvalidTag

    from marie.executor.agent.invoice_checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'z' * 32)
    proposal = codec.freeze(
        pending_snapshot(),
        tenant='t',
        job='j',
        input_digest='d',
        profile='p',
        generation=1,
    )
    with pytest.raises(InvalidTag):
        codec.restore(proposal.checkpoint, 't', 'j', 'd', 'p', generation=2)
    with pytest.raises(ValueError, match='binding'):
        codec.restore(
            proposal.checkpoint,
            't',
            'j',
            'd',
            'p',
            generation=1,
            binding=(
                proposal.checkpoint_digest,
                'wrong',
                proposal.tool_use_id,
                proposal.note,
            ),
        )


async def test_changed_operation_is_policy_failure_and_never_spends_recovery(
    monkeypatch,
):
    from unittest.mock import Mock

    from marie.executor.agent.invoice_checkpoint import ReviewCheckpoint
    from marie.executor.agent.invoice_runtime import InvoiceRuntime
    from marie.scheduler.repository.agent_reviews import ReviewConflict

    repo = AsyncMock()
    repo.claim.return_value = {
        'attempt_id': 'attempt',
        'image_digest': 'digest',
        'tenant_id': 'tenant',
        'segment_seconds_remaining': 200,
    }
    repo.validate_attempt.return_value = True
    repo.finish.return_value = 'failed'
    runtime = InvoiceRuntime(
        repository=repo,
        runner=None,
        inputs=Mock(),
        checkpoints=ReviewCheckpoint(b'x' * 32),
        client=None,
        model_url='',
        model='pinned',
        profile='digest',
        node='worker',
        queue='pilot',
        tenant='tenant',
    )
    monkeypatch.setattr(
        runtime,
        '_run_guest',
        AsyncMock(side_effect=ReviewConflict('no matching approval')),
    )
    assert await runtime.execute('job') == {'state': 'failed'}
    repo.fail.assert_not_awaited()
    repo.finish.assert_awaited_once_with(
        'job', 'attempt', 'worker', policy_failure=True
    )


async def test_invalid_upstream_response_is_model_failure():
    from marie.executor.agent.invoice_runtime import invoice_completion

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text='invalid'))
    ) as client:
        with pytest.raises(RuntimeError, match='upstream'):
            await invoice_completion(
                client,
                'https://model.invalid/v1/chat/completions',
                'pinned',
                {'model': 'pinned', 'messages': [{'role': 'user', 'content': 'hello'}]},
                AsyncMock(),
            )
