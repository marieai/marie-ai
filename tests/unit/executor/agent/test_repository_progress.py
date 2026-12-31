"""Operator logs must correlate attempts without exposing model or tool content."""

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from marie.instrumentation.context import inject_trace_context
from opentelemetry import trace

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


def test_submission_and_transport_links_are_distinct(item, agent_traces) -> None:
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span('submit'):
        item.submission_trace_context = inject_trace_context()
        with invocation_span(item):
            pass
    with tracer.start_as_current_span('transport'):
        with invocation_span(item):
            pass
    item.submission_trace_context = {'traceparent': 'invalid'}
    with invocation_span(item):
        pass

    first, submission, retry, transport, invalid = agent_traces.get_finished_spans()
    assert first.parent is retry.parent is invalid.parent is None
    assert len(first.links) == 1
    assert first.links[0].attributes['marie.link.kind'] == 'submission'
    assert [
        (link.attributes['marie.link.kind'], link.context.span_id)
        for link in retry.links
    ] == [
        ('submission', submission.context.span_id),
        ('transport', transport.context.span_id),
    ]
    assert not invalid.links


def test_submission_link_survives_scoped_agent_export(
    item: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marie.instrumentation.tenant_scope import TelemetryScope, using_telemetry_scope
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from marie.serve.instrumentation.scoped_traces import ClaimSpanProcessor

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(ClaimSpanProcessor(SimpleSpanProcessor(exporter)))
    monkeypatch.setattr(trace, 'get_tracer', provider.get_tracer)
    scope = TelemetryScope(str(item.claim.claim_input.organization_id), str(uuid4()))
    try:
        tracer = provider.get_tracer('test')
        with tracer.start_as_current_span('POST /api/v1/invoke') as gateway:
            origin = gateway.get_span_context()
            item.submission_trace_context = inject_trace_context()
        with using_telemetry_scope(scope), invocation_span(item):
            pass
        provider.force_flush()
        gateway, span = exporter.get_finished_spans()
        assert "marie.visibility" not in gateway.resource.attributes
        resource = encode_spans([span]).resource_spans[0]
        saved = resource.scope_spans[0].spans[0]
        assert not saved.parent_span_id
        assert saved.trace_id.hex() != f'{origin.trace_id:032x}'
        (link,) = saved.links
        assert link.trace_id.hex() == f'{origin.trace_id:032x}'
        assert link.span_id.hex() == f'{origin.span_id:016x}'
        assert {a.key: a.value.string_value for a in link.attributes} == {
            'marie.link.kind': 'submission'
        }
        attrs = {a.key: a.value.string_value for a in resource.resource.attributes}
        assert attrs['marie.workspace_id'] == scope.workspace_id
    finally:
        provider.shutdown()


async def test_claimed_attempt_uses_normal_tracing(item, agent_traces, monkeypatch):
    from marie.instrumentation.tenant_scope import TelemetryScope, using_telemetry_scope

    monkeypatch.delenv('MARIE_AGENT_TRACE_WRITER', raising=False)
    with using_telemetry_scope(
        TelemetryScope(str(item.claim.claim_input.organization_id))
    ):
        with track_run(logging.getLogger(__name__), item) as run, invocation_span(item):
            await run.relay(AsyncMock(return_value=b'ok'), b'task')
            ToolActivity(item, None).begin('id', 'lookup').end()
    spans = agent_traces.get_finished_spans()
    assert len(spans) == 3
    assert {span.name for span in spans} >= {'agent.invoke', 'agent.model.call'}
    assert len({span.context.trace_id for span in spans}) == 1


async def test_conversation_groups_distinct_turn_traces(item, agent_traces):
    thread = str(uuid4())
    dags = [str(uuid4()), str(uuid4())]
    origins = {dag: (uuid4().hex, uuid4().hex[:16]) for dag in dags}
    for dag, (trace_id, span_id) in origins.items():
        item.submission_trace_context = {'traceparent': f'00-{trace_id}-{span_id}-01'}
        item.dag_id = dag
        item.claim.claim_input.job_id = uuid4()
        item.claim.claim_input.run_attempt_id = uuid4()
        with track_run(logging.getLogger(__name__), item) as run:
            run.session_id = thread
            with invocation_span(item):
                await run.relay(AsyncMock(return_value=b'ok'), b'task')
                activity = ToolActivity(item, None)
                activity.begin('lookup', 'lookup').end()
    spans = agent_traces.get_finished_spans()
    assert len(spans) == 6
    assert {s.attributes['session.id'] for s in spans} == {thread}
    traces = {
        s.attributes['marie.dag_id']: s.context.trace_id
        for s in spans
        if s.name == 'agent.invoke'
    }
    assert set(traces) == set(dags)
    assert len(set(traces.values())) == 2
    for span in spans:
        dag = span.attributes['marie.dag_id']
        assert traces[dag] == span.context.trace_id
        if span.name == 'agent.invoke':
            assert span.parent is None
            (link,) = span.links
            assert link.attributes == {'marie.link.kind': 'submission'}
            assert (
                f'{link.context.trace_id:032x}',
                f'{link.context.span_id:016x}',
            ) == origins[dag]
        else:
            assert not span.links


async def test_unscoped_session_and_export_share_attempt_without_private_content(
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


@pytest.mark.parametrize("hidden,board", [(False, False), (True, False), (False, True)])
async def test_claimed_agent_content_stays_on_spans(
    item, agent_traces, monkeypatch, caplog, hidden, board
):
    from marie.instrumentation.tenant_scope import TelemetryScope, using_telemetry_scope

    from marie.executor.agent.repository_progress import record_content

    for key in ("INPUTS", "OUTPUTS"):
        monkeypatch.setenv(f"OPENINFERENCE_HIDE_{key}", str(hidden).lower())
    caplog.set_level(logging.INFO)
    scope = TelemetryScope(str(item.claim.claim_input.organization_id))
    messages = [{"role": "user", "content": "synthetic prompt"}]
    reply = {"role": "assistant", "content": "synthetic answer"}
    body = json.dumps({"messages": messages, "api_key": "credential"}).encode()
    response = json.dumps(
        {"choices": [{"message": reply}], "headers": {"token": "credential"}}
    ).encode()
    with (
        using_telemetry_scope(scope),
        track_run(logging.getLogger(__name__), item) as run,
        invocation_span(item) as root,
    ):
        run.private_board = board
        record_content(root, request="synthetic task", response="synthetic result")
        assert await run.relay(AsyncMock(return_value=response), body) == response
        tool = ToolActivity(item, None).begin("call", "lookup")
        record_content(
            tool,
            request={"query": "synthetic search", "token": "credential"},
            response={"count": 3},
            tool=True,
        )
        tool.end()
    model, tool, root = agent_traces.get_finished_spans()
    assert "synthetic" not in caplog.text
    assert all("credential" not in span.to_json() for span in (model, tool, root))
    if hidden or board:
        assert all("synthetic" not in span.to_json() for span in (model, tool, root))
        return
    assert root.attributes["input.value"] == "synthetic task"
    assert root.attributes["output.value"] == "synthetic result"
    assert json.loads(model.attributes["input.value"]) == messages
    assert json.loads(model.attributes["output.value"]) == [reply]
    assert json.loads(tool.attributes["input.value"]) == {"query": "synthetic search"}
    assert json.loads(tool.attributes["output.value"]) == {"count": 3}
