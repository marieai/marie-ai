from __future__ import annotations

import asyncio
import copy
import hashlib
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.agent.config import FirecrackerConfig


def configuration(tmp_path):
    return dict(
        supervisor_socket=tmp_path / 'control',
        profile_dir=tmp_path,
        profile_digest='a' * 64,
        profile_public_key='test',
        capability='invoice',
        input_root=tmp_path,
        checkpoint_key_env='TEST_CHECKPOINT_KEY',
        database_dsn_env='TEST_CHECKPOINT_DSN',
    )


def test_invoice_configuration_requires_deployment_bindings(tmp_path):
    fields = configuration(tmp_path)
    config = FirecrackerConfig.model_validate(fields)
    assert config.capability == 'invoice'
    for name in ('input_root', 'checkpoint_key_env', 'database_dsn_env'):
        with pytest.raises(ValueError):
            FirecrackerConfig.model_validate(
                {key: value for key, value in fields.items() if key != name}
            )
    with pytest.raises(ValueError):
        FirecrackerConfig.model_validate(
            {**fields, 'checkpoint_key_env': 'secret-value=literal'}
        )


@pytest.mark.parametrize('capability', [None, 'text'])
def test_invoice_worker_requires_signed_invoice_profile(
    tmp_path, monkeypatch, capability
):
    from marie.executor.agent.durable import DurableFirecrackerExecution

    monkeypatch.setattr(
        'marie.executor.agent.firecracker.load_profile',
        lambda *args, **kwargs: {'model': 'fixture', 'capability': capability},
    )
    with pytest.raises(ValueError, match='signed'):
        DurableFirecrackerExecution(
            FirecrackerConfig.model_validate(configuration(tmp_path)), None, None
        )


@pytest.fixture
def invoice_notes(monkeypatch):
    from marie_workflow_examples.invoice import notes

    monkeypatch.setattr(notes, 'published_notes', AsyncMock(return_value=[]))
    monkeypatch.setattr(notes, 'publish_note', AsyncMock())
    return notes


@pytest.fixture
def execution(tmp_path, monkeypatch, invoice_notes):
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    from marie.executor.agent.durable import DurableFirecrackerExecution
    from tests.integration.agent.test_invoice_checkpoint import pending_snapshot

    monkeypatch.setattr(
        'marie.executor.agent.firecracker.load_profile',
        lambda *a, **k: {
            'model': 'fixture',
            'model_url': 'https://model.example/v1/chat/completions',
            'sdk_version': '1.69.0',
            'capability': 'invoice',
        },
    )
    content = b'%PDF-1.4 example'
    (tmp_path / 'invoice.pdf').write_bytes(content)
    params = {
        'task': 'Read invoice',
        'document_id': 'doc',
        'document_revision': 1,
        'input_path': 'invoice.pdf',
        'input_sha256': hashlib.sha256(content).hexdigest(),
    }
    job_id, session, attempt = (str(uuid4()) for _ in range(3))
    scope = {'organization_id': str(uuid4())}
    job = {
        'id': job_id,
        'session_id': session,
        'current_suspension_id': None,
        'organization_id': scope['organization_id'],
        'data': {'metadata': {'op_params': params}},
    }
    phases = []
    store = SimpleNamespace(
        execution=AsyncMock(return_value=(job, None)),
        suspend=AsyncMock(),
        confirm_cleanup=AsyncMock(),
        load=AsyncMock(),
        pool=object(),
    )
    wait = {'id': str(uuid4())}

    async def suspend(**kwargs):
        phases.append('persist')
        return wait

    async def confirm(*args, **kwargs):
        phases.append('confirm')

    store.suspend.side_effect = suspend
    store.confirm_cleanup.side_effect = confirm
    worker = DurableFirecrackerExecution(
        FirecrackerConfig.model_validate(configuration(tmp_path)), None, None
    )
    codec = ReviewCheckpoint(b'x' * 32)
    monkeypatch.setattr(worker, '_resources', AsyncMock(return_value=(store, codec)))
    host, guest = socket.socketpair()

    class Lease:
        def __enter__(self):
            phases.append('acquire')
            return host

        def __exit__(self, *args):
            phases.append('release')
            host.close()

    lease = Lease()
    monkeypatch.setattr(
        'deploy.firecracker.supervisor.SupervisorClient',
        lambda *a, **k: SimpleNamespace(open=lambda *a, **k: lease),
    )
    frames = [
        ('ready', 'boot', {'protocol': 1}),
        (
            'suspended',
            'turn',
            {
                'snapshot': pending_snapshot(),
                'interrupt_id': 'opaque',
                'tool_use_id': 't-1',
                'name': 'publish_invoice_note',
                'arguments': {'note': 'Total 25.00'},
            },
        ),
    ]
    sent = []

    class Channel:
        def __init__(self, _conn):
            pass

        def receive(self):
            return frames.pop(0)

        def send(self, *message):
            sent.append(message)

    monkeypatch.setattr('marie.executor.agent.durable.Channel', Channel)
    parameters = {
        'job_id': job_id,
        'run_attempt_id': attempt,
        'run_owner': 'owner',
        'payload': {'op_params': params},
    }
    yield worker, store, codec, job, parameters, phases, frames, sent, wait
    host.close()
    guest.close()


async def test_suspension_persists_ciphertext_before_positive_teardown(execution):
    worker, store, _, job, parameters, phases, _, sent, wait = execution
    result = await worker.execute(
        'Read invoice', 'system', parameters, submitted_task='Read invoice'
    )
    assert result == {'job_suspension': wait}
    assert phases == ['acquire', 'persist', 'release', 'confirm']
    record = store.suspend.await_args.kwargs
    assert b'Total 25.00' not in record['checkpoint']
    assert record['interrupt']['arguments'] == {'note': 'Total 25.00'}
    assert record['proposal']['document_id'] == 'doc'
    assert record['reason'] == 'human_approval'
    assert sent[0][0] == 'start' and sent[0][2]['durable'] is True
    assert 'snapshot' not in result and 'job_output' not in result


@pytest.mark.parametrize('mutation', ['task', 'path', 'digest'])
async def test_input_authority_rejected_before_vm_acquisition(execution, mutation):
    worker, _, _, job, parameters, phases, _, _, _ = execution
    fields = job['data']['metadata']['op_params']
    if mutation == 'task':
        fields['task'] = 'Different task'
    elif mutation == 'path':
        fields['input_path'] = '../outside.pdf'
    else:
        fields['input_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        await worker.execute(
            'Read invoice', 'system', parameters, submitted_task='Read invoice'
        )
    assert phases == []


async def test_suspension_marker_bypasses_final_text_guardrails(tmp_path, monkeypatch):
    from marie.executor.agent import AgentExecutor
    from marie.executor.agent.durable import DurableFirecrackerExecution

    monkeypatch.setattr(
        'marie.executor.agent.firecracker.load_profile',
        lambda *a, **k: {'model': 'fixture', 'capability': 'invoice'},
    )
    marker = {'job_suspension': {'id': str(uuid4())}}
    monkeypatch.setattr(
        DurableFirecrackerExecution, 'execute', AsyncMock(return_value=marker)
    )
    executor = AgentExecutor(firecracker=configuration(tmp_path))
    executor._run_after_guardrails = AsyncMock(
        side_effect=AssertionError('No final text exists')
    )
    params = {
        'job_id': str(uuid4()),
        'run_attempt_id': str(uuid4()),
        'run_owner': 'owner',
        'payload': {
            'op_params': {
                'task': 'Read invoice',
                'document_id': 'doc',
                'document_revision': 1,
                'input_path': 'invoice.pdf',
                'input_sha256': 'b' * 64,
            }
        },
    }
    assert await executor.execute_endpoint(DocList[TextDoc](), params) == marker


def resumed(execution, approved=True):
    from marie_workflow_examples.invoice import notes

    from tests.integration.agent.test_invoice_checkpoint import pending_snapshot

    worker, store, codec, job, parameters, _, frames, _, wait = execution
    fields = job['data']['metadata']['op_params']
    scope = {'organization_id': job['organization_id']}
    proposal = codec.freeze(
        pending_snapshot(),
        organization_id=scope['organization_id'],
        suspension_id=wait['id'],
        job=f"{job['id']}:{job['session_id']}",
        input_digest=fields['input_sha256'],
        profile=worker.config.profile_digest,
    )
    prior = {
        **wait,
        'reason': 'human_approval',
        'interrupt': {
            'name': 'publish_invoice_note',
            'tool_use_id': 't-1',
            'arguments': {'note': proposal.note},
            'interrupt_id': proposal.interrupt_id,
            'checkpoint_digest': proposal.checkpoint_digest,
            'input_sha256': fields['input_sha256'],
            'profile_digest': worker.config.profile_digest,
        },
        'proposal': {'document_id': 'doc', 'document_revision': 1},
        'resume_event': {'data': {'decision': 'approve' if approved else 'reject'}},
    }
    job['current_suspension_id'] = wait['id']
    store.execution.return_value = job, prior
    store.load.return_value = prior, proposal.checkpoint
    receipt = {
        'effect_id': str(uuid4()),
        'job_id': job['id'],
        'session_id': job['session_id'],
        'suspension_id': wait['id'],
        'name': 'publish_invoice_note',
        'arguments': {'note': proposal.note},
    }
    notes.publish_note.return_value = receipt
    frames[1:] = (
        [
            (
                'tool_request',
                'tool-1',
                {
                    key: prior['interrupt'][key]
                    for key in ('name', 'tool_use_id', 'arguments')
                },
            )
        ]
        if approved
        else []
    )
    return prior, receipt


async def test_approved_continuation_publishes_exact_call_and_returns_receipt(
    execution,
    invoice_notes,
):
    from marie_workflow_examples.invoice.checkpoint import canonical

    worker, store, _, job, parameters, phases, frames, sent, _ = execution
    prior, receipt = resumed(execution)
    frames.append(('terminal', 'turn', {'text': 'Published'}))
    result = await worker.execute(
        'Read invoice', 'system', parameters, submitted_task='Read invoice'
    )
    assert result == {'job_output': {'text': 'Published', 'effects': [receipt]}}
    assert sent[0][0] == 'resume' and sent[0][2]['approved'] is True
    assert sent[1] == (
        'tool_result',
        'tool-1',
        {'approved': True, 'result': canonical(receipt).decode()},
    )
    invoice_notes.publish_note.assert_awaited_once_with(
        store,
        prior['id'],
        run_owner=parameters['run_owner'],
        run_attempt_id=parameters['run_attempt_id'],
        tool_use_id=prior['interrupt']['tool_use_id'],
        note=prior['interrupt']['arguments']['note'],
        organization_id=job['organization_id'],
    )
    assert phases == ['acquire', 'release']
    store.suspend.assert_not_awaited()


async def test_denied_continuation_keeps_prior_effects_without_publishing(
    execution, invoice_notes
):
    worker, store, _, job, parameters, _, frames, sent, _ = execution
    resumed(execution, approved=False)
    previous = [{'effect_id': 'earlier-publication'}]
    invoice_notes.published_notes.return_value = previous
    frames.append(('terminal', 'turn', {'text': 'Denied'}))
    result = await worker.execute(
        'Read invoice', 'system', parameters, submitted_task='Read invoice'
    )
    invoice_notes.published_notes.assert_awaited_once_with(
        store.pool, job['id'], job['session_id']
    )
    assert result['job_output']['effects'] == previous
    assert sent[0][2]['approved'] is False
    invoice_notes.publish_note.assert_not_awaited()


@pytest.mark.parametrize('mutation', ['denied', 'arguments', 'tool_use_id', 'name'])
async def test_tool_effect_rejects_unapproved_guest_call(
    execution, invoice_notes, mutation
):
    from deploy.firecracker.transport import ProtocolError

    worker, store, _, _, parameters, _, frames, _, _ = execution
    resumed(execution)
    if mutation == 'denied':
        store.load.return_value[0]['resume_event']['data']['decision'] = 'reject'
    else:
        frames[1][2][mutation] = (
            {'note': 'Changed'} if mutation == 'arguments' else 'changed'
        )
    with pytest.raises(ProtocolError, match='approved'):
        await worker.execute(
            'Read invoice', 'system', parameters, submitted_task='Read invoice'
        )
    invoice_notes.publish_note.assert_not_awaited()


async def test_second_suspend_rejects_forged_new_receipt(execution):
    from deploy.firecracker.transport import ProtocolError
    from tests.integration.agent.test_invoice_checkpoint import second_snapshot

    worker, store, _, _, parameters, phases, frames, _, _ = execution
    resumed(execution)
    frames.append(
        (
            'suspended',
            'turn',
            {
                'snapshot': second_snapshot(),
                'interrupt_id': 'opaque',
                'tool_use_id': 't-2',
                'name': 'publish_invoice_note',
                'arguments': {'note': 'Total 25.00'},
            },
        )
    )
    with pytest.raises(ProtocolError, match='receipt'):
        await worker.execute(
            'Read invoice', 'system', parameters, submitted_task='Read invoice'
        )
    store.suspend.assert_not_awaited()
    assert phases == ['acquire', 'release']


async def test_second_suspend_persists_bound_receipt(execution):
    from marie_workflow_examples.invoice.checkpoint import canonical

    from tests.integration.agent.test_invoice_checkpoint import second_snapshot

    worker, store, _, _, parameters, phases, frames, _, _ = execution
    _, receipt = resumed(execution)
    snapshot = second_snapshot()
    snapshot['data']['messages'][2]['content'][0]['toolResult']['content'] = [
        {'text': canonical(receipt).decode()}
    ]
    frames.append(
        (
            'suspended',
            'turn',
            {
                'snapshot': snapshot,
                'interrupt_id': 'opaque',
                'tool_use_id': 't-2',
                'name': 'publish_invoice_note',
                'arguments': {'note': 'Total 25.00'},
            },
        )
    )
    await worker.execute(
        'Read invoice', 'system', parameters, submitted_task='Read invoice'
    )
    assert store.suspend.await_args.kwargs['interrupt']['tool_use_id'] == 't-2'
    assert phases == ['acquire', 'persist', 'release', 'confirm']


async def test_repeated_cancellation_during_persist_still_releases_and_confirms(
    execution,
):
    worker, store, _, _, parameters, phases, _, _, wait = execution
    entered, proceed = asyncio.Event(), asyncio.Event()

    async def suspend(**kwargs):
        entered.set()
        await proceed.wait()
        phases.append('persist')
        return wait

    store.suspend.side_effect = suspend
    task = asyncio.create_task(
        worker.execute(
            'Read invoice', 'system', parameters, submitted_task='Read invoice'
        )
    )
    await asyncio.wait_for(entered.wait(), 3)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert phases == ['acquire', 'persist', 'release', 'confirm']


async def test_failed_positive_cleanup_never_confirms_suspension(
    execution, monkeypatch
):
    worker, store, _, _, parameters, phases, _, _, _ = execution
    monkeypatch.setattr(
        'marie.executor.agent.durable.release_lease',
        AsyncMock(side_effect=RuntimeError('cleanup failed')),
    )
    with pytest.raises(RuntimeError, match='cleanup failed'):
        await worker.execute(
            'Read invoice', 'system', parameters, submitted_task='Read invoice'
        )
    assert phases == ['acquire', 'persist']
    store.confirm_cleanup.assert_not_awaited()


async def test_execution_deadline_does_not_cancel_durable_commit(execution):
    worker, store, _, _, parameters, phases, _, _, wait = execution
    worker.config = worker.config.model_copy(update={'timeout_seconds': 0.03})

    async def suspend(**kwargs):
        await asyncio.sleep(0.08)
        phases.append('persist')
        return wait

    store.suspend.side_effect = suspend
    result = await worker.execute(
        'Read invoice', 'system', parameters, submitted_task='Read invoice'
    )
    assert result == {'job_suspension': wait}
    assert phases == ['acquire', 'persist', 'release', 'confirm']


@pytest.mark.parametrize('pool_failure', [False, True])
async def test_executor_async_close_always_awaits_base_shutdown(
    monkeypatch, pool_failure
):
    from marie.executor.agent import AgentExecutor
    from marie.executor.marie_executor import MarieExecutor

    executor = AgentExecutor()
    pool_close = AsyncMock(
        side_effect=RuntimeError('close failed') if pool_failure else None
    )
    executor._isolated_execution = SimpleNamespace(aclose=pool_close)
    base_close = AsyncMock()
    monkeypatch.setattr(MarieExecutor, 'aclose', base_close)
    if pool_failure:
        with pytest.raises(RuntimeError, match='close failed'):
            await executor.aclose()
    else:
        await executor.aclose()
    pool_close.assert_awaited_once()
    base_close.assert_awaited_once()


@pytest.mark.parametrize(
    'mutation', ['model', 'url', 'tool_schema', 'image', 'foreign_call']
)
async def test_model_broker_rejects_capability_override(execution, mutation):
    from deploy.firecracker.transport import ProtocolError
    from marie.executor.agent.durable import SYSTEM_MESSAGE, TOOL

    worker = execution[0]
    body = {
        'model': 'fixture',
        'stream': False,
        'tools': [copy.deepcopy(TOOL)],
        'messages': [
            {'role': 'system', 'content': SYSTEM_MESSAGE},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'Invoice'}]},
        ],
    }
    if mutation == 'model':
        body['model'] = 'other'
    elif mutation == 'url':
        body['base_url'] = 'https://external.example'
    elif mutation == 'tool_schema':
        body['tools'][0]['function']['name'] = 'other'
    elif mutation == 'image':
        body['messages'][1]['content'] = [
            {'type': 'image_url', 'image_url': {'url': 'https://external.example'}}
        ]
    else:
        body['messages'].append(
            {
                'role': 'assistant',
                'tool_calls': [
                    {
                        'type': 'function',
                        'id': 'call',
                        'function': {'name': 'external', 'arguments': '{}'},
                    }
                ],
            }
        )
    with pytest.raises(ProtocolError):
        await worker._model(body)


async def test_native_model_history_uses_fixed_deployment_limits(
    execution, monkeypatch
):
    import json

    import httpx

    from marie.executor.agent.durable import SYSTEM_MESSAGE, TOOL

    worker = execution[0]
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{'message': {'content': 'Done'}}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        'marie.executor.agent.durable.httpx.AsyncClient',
        lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(respond)),
    )
    body = {
        'model': 'fixture',
        'stream': False,
        'tools': [TOOL],
        'messages': [
            {'role': 'system', 'content': SYSTEM_MESSAGE},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'Read invoice'}]},
            {
                'role': 'assistant',
                'tool_calls': [
                    {
                        'id': 't-1',
                        'type': 'function',
                        'function': {
                            'name': 'publish_invoice_note',
                            'arguments': '{"note":"Total 25.00"}',
                        },
                    }
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 't-1',
                'content': '{"effect_id":"receipt"}',
            },
        ],
    }
    assert (await worker._model(body))['choices'][0]['message']['content'] == 'Done'
    assert str(requests[0].url) == worker.profile['model_url']
    assert json.loads(requests[0].content) == {
        **body,
        'max_tokens': worker.config.max_tokens,
    }


async def test_resume_uses_authenticated_pages_without_reopening_input(
    execution, monkeypatch
):
    worker, _, _, _, parameters, _, frames, _, _ = execution
    resumed(execution, approved=False)
    frames.append(('terminal', 'turn', {'text': 'Denied'}))
    monkeypatch.setattr(
        worker,
        '_input_image',
        lambda *args: pytest.fail('Input must be restored from the checkpoint'),
    )
    await worker.execute(
        'Read invoice', 'system', parameters, submitted_task='Read invoice'
    )


async def test_corrupted_checkpoint_rejected_before_vm_acquisition(execution):
    from cryptography.exceptions import InvalidTag

    worker, store, _, _, parameters, phases, _, _, _ = execution
    resumed(execution)
    prior, ciphertext = store.load.return_value
    store.load.return_value = prior, ciphertext[:-1] + bytes([ciphertext[-1] ^ 1])
    with pytest.raises((InvalidTag, ValueError)):
        await worker.execute(
            'Read invoice', 'system', parameters, submitted_task='Read invoice'
        )
    assert phases == []


async def test_symlink_input_cannot_escape_root(execution, tmp_path):
    worker, _, _, job, parameters, phases, _, _, _ = execution
    (tmp_path / 'link.pdf').symlink_to(tmp_path / 'invoice.pdf')
    job['data']['metadata']['op_params']['input_path'] = 'link.pdf'
    with pytest.raises(OSError):
        await worker.execute(
            'Read invoice', 'system', parameters, submitted_task='Read invoice'
        )
    assert phases == []


async def test_checkpoint_sealed_for_an_integer_generation_is_rejected(execution):
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from marie_workflow_examples.invoice.checkpoint import canonical

    from tests.integration.agent.test_invoice_checkpoint import pending_snapshot

    worker, store, _, job, parameters, phases, _, _, _ = execution
    prior, _ = resumed(execution, approved=False)
    key = b'x' * 32
    key_id = hashlib.sha256(b'marie-invoice-key-v1' + key).digest()[:8]
    nonce = bytes(range(12))
    aad = (
        canonical(
            [
                '1.69.0',
                job['organization_id'],
                f"{job['id']}:{job['session_id']}",
                2,
                job['data']['metadata']['op_params']['input_sha256'],
                worker.config.profile_digest,
            ]
        )
        + key_id
    )
    sealed = (
        key_id + nonce + AESGCM(key).encrypt(nonce, canonical(pending_snapshot()), aad)
    )
    store.load.return_value = prior, sealed
    with pytest.raises(InvalidTag):
        await worker.execute(
            'Read invoice', 'system', parameters, submitted_task='Read invoice'
        )
    assert phases == []
