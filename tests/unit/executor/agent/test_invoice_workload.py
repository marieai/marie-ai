"""Invoice review uses one sandbox invocation per durable scheduler segment."""

import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from marie_workflow_examples.invoice import notes, workload

from marie.scheduler.suspension import suspension_id_for_attempt
from tests.integration.agent.test_invoice_checkpoint import pending_snapshot


@pytest.fixture
def execution(tmp_path, monkeypatch):
    source = tmp_path / 'invoice.pdf'
    source.write_bytes(b'%PDF-synthetic')
    params = dict(
        task='Review invoice',
        model='agent-model',
        workload='invoice',
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        document_id='invoice17',
        document_revision=1,
        input_path=source.name,
    )
    parameters = dict(
        job_id=str(uuid4()),
        run_attempt_id=str(uuid4()),
        run_owner='scheduler',
        payload={'op_params': params},
    )
    job = dict(
        id=parameters['job_id'],
        organization_id=str(uuid4()),
        session_id=str(uuid4()),
        data={'metadata': {'op_params': params}},
    )
    wait = dict(
        id=suspension_id_for_attempt(parameters['run_attempt_id']),
        job_id=job['id'],
        organization_id=job['organization_id'],
        session_id=job['session_id'],
    )
    store = SimpleNamespace(
        pool=None,
        suspend=AsyncMock(return_value=wait),
        execution=AsyncMock(return_value=(job, None)),
        load=AsyncMock(),
    )
    origin = dict(
        snapshot=pending_snapshot(),
        interrupt_id='opaque',
        tool_use_id='t-1',
        name='publish_invoice_note',
        arguments={'note': 'Total 25.00'},
        published_call=None,
    )
    invoke = AsyncMock(side_effect=lambda _: copy.deepcopy(origin))
    monkeypatch.setattr(notes, 'published_notes', AsyncMock(return_value=[]))
    monkeypatch.setattr(notes, 'publish_note', AsyncMock())

    async def run():
        return await workload.run_invoice(
            'Review invoice',
            parameters,
            store=store,
            input_root=tmp_path,
            profile_digest='a' * 64,
            invoke=invoke,
        )

    return run, parameters, job, store, wait, invoke


@pytest.mark.parametrize('approved', [True, False])
async def test_wait_and_resume_with_exact_receipt(execution, approved, tmp_path):
    run, parameters, job, store, wait, invoke = execution
    assert await run() == {'job_suspension': {'id': wait['id']}}
    record = store.suspend.await_args.kwargs
    assert json.loads(record['checkpoint'])['snapshot'] == pending_snapshot()
    assert record['proposal']['note'] == 'Total 25.00'
    assert 'pdf' in invoke.await_args.args[0]
    (tmp_path / 'invoice.pdf').unlink()
    parameters['run_attempt_id'] = str(uuid4())
    prior = {
        **wait,
        **{k: record[k] for k in ('reason', 'interrupt', 'proposal')},
        'resume_event': {'data': {'decision': 'approve' if approved else 'reject'}},
    }
    store.execution.return_value = (job, prior)
    store.load.return_value = prior, record['checkpoint']
    receipt = notes.approved_receipt(prior, 't-1', 'Total 25.00')
    notes.publish_note.return_value = receipt
    invoke.side_effect = lambda _: {
        'text': 'Finished',
        'published_call': 't-1' if approved else None,
    }
    assert await run() == {
        'job_output': {'text': 'Finished', 'effects': [receipt] if approved else []}
    }
    assert notes.publish_note.await_count == int(approved)
    assert 'pdf' not in invoke.await_args.args[0]
    store.load.return_value = (
        prior,
        record['checkpoint'].replace(b'Total 25.00', b'Total 45.00'),
    )
    with pytest.raises(ValueError):
        await run()
    assert invoke.await_count == 2


@pytest.mark.parametrize('change', ['digest', 'task', 'traversal', 'symlink'])
async def test_invalid_input_stops_before_invocation(execution, tmp_path, change):
    run, parameters, _, _, _, invoke = execution
    params = parameters['payload']['op_params']
    if change == 'symlink':
        (tmp_path / 'link.pdf').symlink_to(tmp_path / 'invoice.pdf')
        params['input_path'] = 'link.pdf'
    else:
        params.update(
            {
                'digest': {'input_sha256': 'f' * 64},
                'task': {'task': 'Different'},
                'traversal': {'input_path': '../invoice.pdf'},
            }[change]
        )
    with pytest.raises((OSError, ValueError)):
        await run()
    invoke.assert_not_awaited()
