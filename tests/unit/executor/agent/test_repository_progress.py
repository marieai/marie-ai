"""Operator logs must correlate attempts without exposing model or tool content."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from marie.executor.agent.repository_activity import ToolActivity, invocation_span
from marie.executor.agent.repository_composition import CompositionRun
from marie.executor.agent.repository_progress import current_run, track_run
from tests.fixtures.agent_traces import agent_traces as agent_traces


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
        activity.started_tool('file_read', 'private id')
        activity.pending = ('private id', activity.begin('private id', 'file_read'))
        activity.observe({'receipt': 'private id', 'status': 'success'})
        activity.observe({'usage': {'inputTokens': 4, 'outputTokens': 3}})
        metrics = run.metrics()
        assert metrics['usage'] == {'inputTokens': 4, 'outputTokens': 3}
        assert len(metrics['modelStartedAtMs']) == len(metrics['modelMs']) == 1
        (tool,) = metrics['toolTimings']
        assert tool['name'] == 'file_read' and tool['source'] == 'builtin'
        assert tool['success'] and tool['durationMs'] >= 0
        assert 'private prompt' not in str(metrics) and 'private response' not in str(
            metrics
        )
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
        graph.review = SimpleNamespace(item=item, composition=None)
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


async def test_session_and_export_share_attempt_and_private_content_is_excluded(
    item, agent_traces
):
    with track_run(logging.getLogger(__name__), item) as run:
        run.model_id = 'test-model'
        with invocation_span(item):
            run.record_skill('review', 'bm25', score=0.75)
            await asyncio.create_task(
                run.relay(
                    AsyncMock(return_value=b'private response'), b'private prompt'
                )
            )
            activity = ToolActivity(item, None)
            span = activity.begin('lookup-1', 'lookup')
            span.set_attribute('tool.name', 'lookup')
            span.set_attribute('marie.mcp.server_id', 'registration')
            activity.started_tool('lookup', 'lookup-1', mcp=True)
            activity.pending = ('lookup-1', span)
            activity.finish('success')
            activity.observe({'usage': {'totalTokens': 42}})
        metrics = run.metrics()

    skill, model, tool, root = agent_traces.get_finished_spans()
    assert root.name == 'agent.invoke'
    assert root.attributes['llm.token_count.total'] == 42
    assert metrics['traceId'] == f'{root.context.trace_id:032x}'
    assert model.attributes['llm.model_name'] == 'test-model'
    assert model.attributes['openinference.span.kind'] == 'LLM'
    assert model.attributes['marie.model.call'] == 1
    assert skill.attributes['marie.skill.score'] == 0.75
    assert tool.attributes['marie.tool_call_id'] == metrics['toolTimings'][0]['callId']
    for child in (skill, model, tool):
        assert child.parent.span_id == root.context.span_id
        assert child.attributes['marie.job_id'] == str(item.claim.claim_input.job_id)
        assert child.attributes['marie.run_attempt_id'] == str(
            item.claim.claim_input.run_attempt_id
        )
        assert child.attributes['session.id'] == item.dag_id
        assert 'private' not in child.to_json()


async def test_model_failure_has_no_exception_body(item, agent_traces):
    with track_run(logging.getLogger(__name__), item) as run:
        with pytest.raises(TimeoutError), invocation_span(item):
            await run.relay(
                AsyncMock(side_effect=TimeoutError('private error')), b'private'
            )
    model, root = agent_traces.get_finished_spans()
    for span in (model, root):
        assert span.status.status_code.name == 'ERROR'
        assert 'private' not in span.to_json()


@pytest.mark.asyncio
async def test_graph_records_new_visits_before_final_result() -> None:
    from unittest.mock import Mock

    from marie.agent_composition import GraphPlan

    graph = object.__new__(CompositionRun)
    graph.activities = [SimpleNamespace(pending=False)]
    graph.pair = []
    graph.plan = object.__new__(GraphPlan)
    graph.review = SimpleNamespace(visits=[{'id': 'first'}])
    graph._complete = Mock()
    segment = (b'next', {})
    graph._graph_step = AsyncMock(side_effect=[segment, None])
    graph.record = AsyncMock()
    assert await graph.advance({}) == segment
    graph.record.assert_awaited_once_with('running')
    graph.review.visits.append({'id': 'last'})
    assert await graph.advance({}) is None
    graph.record.assert_awaited_once_with('running')
