"""Operator logs must correlate attempts without exposing model or tool content."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from marie.executor.agent.repository_activity import ToolActivity
from marie.executor.agent.repository_composition import CompositionRun
from marie.executor.agent.repository_progress import current_run, track_run


@pytest.fixture
def item():
    return SimpleNamespace(
        claim=SimpleNamespace(
            claim_input=SimpleNamespace(
                job_id=uuid4(), run_attempt_id=uuid4(), organization_id=uuid4()
            )
        ),
        binding=SimpleNamespace(target=SimpleNamespace(agent_id=uuid4())),
        dag_id=str(uuid4()),
    )


async def test_relay_and_tool_receipt_are_correlated(item, caplog):
    caplog.set_level(logging.INFO)
    relay = AsyncMock(return_value=b'private response')
    with track_run(logging.getLogger(__name__), item) as run:
        reply = await asyncio.create_task(run.relay(relay, b'private prompt'))
        assert reply == b'private response'
        relay.assert_awaited_once_with(b'private prompt')
        activity = ToolActivity(item, None)
        activity.started_tool('file_read')
        activity.pending = ('private id', activity.begin('private id', 'file_read'))
        activity.observe({'receipt': 'private id', 'status': 'success'})
        activity.observe({'usage': {'inputTokens': 4, 'outputTokens': 3}})
        run.finish('completed')
    assert current_run.get() is None
    assert str(item.binding.target.agent_id) in caplog.text
    assert str(item.claim.claim_input.run_attempt_id) in caplog.text
    assert 'Model request #1' in caplog.text
    assert 'Model response #1 duration_ms=' in caplog.text
    assert 'Tool finished name=file_read status=success' in caplog.text
    assert 'model_calls=1 tool_calls=1 input_tokens=4 output_tokens=3' in caplog.text
    assert 'total_tokens=' not in caplog.text
    assert 'private' not in caplog.text


async def test_relay_failure_logs_only_stage_and_class(item, caplog):
    relay = AsyncMock(side_effect=TimeoutError('private endpoint'))
    with track_run(logging.getLogger(__name__), item) as run:
        with pytest.raises(TimeoutError) as raised:
            await run.relay(relay, b'private request')
        run.finish('failed', raised.value)
    assert 'stage=model error=TimeoutError' in caplog.text
    assert 'private' not in caplog.text
    assert 'tokens=' not in caplog.text
    assert current_run.get() is None


def test_member_usage_counted_once_when_rolled_up(item, caplog):
    caplog.set_level(logging.INFO)
    with track_run(logging.getLogger(__name__), item) as run:
        graph = object.__new__(CompositionRun)
        graph.review = SimpleNamespace(item=item)
        graph.activities = [ToolActivity(item, None)]
        graph.seen = set()
        member = dict(
            name='Reviewer',
            agentId=str(uuid4()),
            path=['review'],
            manifestDigest='a' * 64,
            grants=[],
        )
        graph._start_visit(
            dict(id='visit', member=member, task='private', call='call'),
            False,
            direct=True,
        )
        graph.activity.observe({'usage': {'totalTokens': 7}})
        graph._finish_visit('result')
        assert graph.activity.usage == run.usage == {'totalTokens': 7}
        run.finish('completed')
    assert 'Member started name=Reviewer' in caplog.text
    assert 'Member finished name=Reviewer status=result' in caplog.text
    assert 'private' not in caplog.text
    assert 'model_calls=' not in caplog.text
    with track_run(logging.getLogger(__name__), item) as next_run:
        assert not next_run.usage
        next_run.finish('waiting_for_review')
    assert 'Run waiting_for_review' in caplog.text
