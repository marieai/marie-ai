"""Exercise a real SDK interrupt and restore it in an independent agent."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from marie.agent import Agent
from marie.agent import repository_tools as guest
from marie.agent.turn_session import TurnSession
from strands.models import Model

from marie.executor.agent.repository_activity import ToolActivity, invocation_span
from marie.executor.agent.repository_review import ReviewPending, pending_call
from marie.executor.agent.repository_tools import call_repository_tool, tool_descriptors
from tests.fixtures.agent_traces import agent_traces as agent_traces


class ReviewModel(Model):
    def get_config(self):
        return {'model_id': 'review'}

    def update_config(self, **kwargs):
        pass

    def structured_output(self, *args, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        yield {'messageStart': {'role': 'assistant'}}
        result = messages[-1]['content'][0].get('toolResult')
        if result:
            yield {'contentBlockStart': {'start': {}}}
            yield {'contentBlockDelta': {'delta': {'text': result['status']}}}
        else:
            call = {'name': 'get_node_defaults', 'toolUseId': 'lookup'}
            yield {'contentBlockStart': {'start': {'toolUse': call}}}
            yield {
                'contentBlockDelta': {
                    'delta': {'toolUse': {'input': '{"method":"BRANCH"}'}}
                }
            }
        yield {'contentBlockStop': {}}
        yield {'messageStop': {'stopReason': 'end_turn' if result else 'tool_use'}}


@pytest.mark.parametrize('approved', [True, False])
def test_fresh_agent_review(approved, monkeypatch, agent_traces):
    ident = str(uuid4())
    grants = [
        {'toolId': ident, 'binding': 'get_node_defaults', 'requireApproval': True}
    ]
    descriptors = tool_descriptors(grants)
    calls = []

    def exchange(request, *, output=None):
        resumed.begin(request['callId'], request['toolId']).end()
        calls.append(request)
        return {'result': 'accepted'}

    def build(session):
        tools = guest.repository_tools(
            [{'toolId': ident, 'enabled': True}], False, descriptors
        )
        return Agent(
            model=ReviewModel(),
            tools=tools,
            callback_handler=None,
            **session.options(),
            **guest.repository_options(guest.RepositoryHooks(descriptors)),
        )

    monkeypatch.setattr(guest, '_exchange', exchange)
    with build(TurnSession('null')) as agent:
        result = agent('Find defaults')
        assert result.stop_reason == 'interrupt'
        snapshot = json.loads(
            json.dumps(agent.take_snapshot(preset='session').to_dict())
        )
    assert not calls
    call = pending_call(snapshot, grants)
    assert call['arguments'] == {'method': 'BRANCH'}
    claim = SimpleNamespace(
        organization_id=uuid4(), job_id=uuid4(), run_attempt_id=uuid4()
    )
    item = SimpleNamespace(
        claim=SimpleNamespace(claim_input=claim),
        binding=SimpleNamespace(target=SimpleNamespace(agent_id=uuid4())),
        dag_id=str(uuid4()),
    )
    review = SimpleNamespace(grants=grants, call=None, approved_visit='', visit_id='')
    with invocation_span(item) as span:
        activity = ToolActivity(item, review)
        with pytest.raises(ReviewPending):
            activity.observe({'usage': {}, 'checkpoint': snapshot})
        with pytest.raises(PermissionError, match='Repeated'):
            activity.observe({'usage': {}, 'checkpoint': snapshot})
        span.add_event('agent.invocation.suspended')

    claim.run_attempt_id = uuid4()
    review.call = call
    session = TurnSession('null')
    with invocation_span(item), build(session) as new_agent:
        resumed = ToolActivity(item, review)
        if not approved:
            resumed.reject()
        result = guest.resume_agent(
            new_agent,
            {
                'snapshot': snapshot,
                'interruptId': call['interrupt_id'],
                'approved': approved,
            },
        )
        assert str(result).strip() == ('success' if approved else 'error')
        state = session.completed('Find defaults')['data']['interrupt_state']
        assert not state['activated'] and not state['interrupts']
    proposal, decision = [
        s for s in agent_traces.get_finished_spans() if s.name == 'agent.tool.dispatch'
    ]
    assert (
        proposal.attributes['marie.tool_call_id']
        == decision.attributes['marie.tool_call_id']
        == 'lookup'
    )
    assert (
        proposal.attributes['marie.run_attempt_id']
        != decision.attributes['marie.run_attempt_id']
    )
    assert [event.name for event in proposal.events] == [
        'agent.tool.proposed',
        'agent.tool.decision',
    ]
    assert decision.events[0].name == 'agent.tool.resumed'
    assert all(event.name != 'agent.tool.proposed' for event in decision.events)
    if not approved:
        assert decision.events[1].attributes['decision'] == 'reject'
        assert all(event.name != 'agent.tool.call' for event in decision.events)
    assert calls == (
        [{'callId': 'lookup', 'toolId': ident, 'arguments': {'method': 'BRANCH'}}]
        if approved
        else []
    )


@pytest.mark.parametrize('binding', ['file_read', 'file_edit', 'file_write', 'shell'])
def test_system_tools_never_run_on_worker(binding):
    assert (
        tool_descriptors([{'binding': binding, 'toolId': str(uuid4())}])[0]['name']
        == binding
    )
    with pytest.raises(PermissionError):
        call_repository_tool(binding, {})


def test_specialist_interrupt_restores_evidence_without_replaying_parent() -> None:
    member = {'id': str(uuid4()), 'name': 'Reader', 'description': 'Find evidence'}
    name = 'ask_' + member['id'].replace('-', '')
    prompts = []

    class Parent(ReviewModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            assert tool_specs[0]['name'] == name
            assert member['description'] in tool_specs[0]['description']
            prompts.append(messages[-1]['content'][0])
            async for event in super().stream(messages):
                if (
                    'contentBlockStart' in event
                    and 'toolUse' in event['contentBlockStart']['start']
                ):
                    event['contentBlockStart']['start']['toolUse']['name'] = name
                if (
                    'contentBlockDelta' in event
                    and 'toolUse' in event['contentBlockDelta']['delta']
                ):
                    event['contentBlockDelta']['delta']['toolUse']['input'] = (
                        '{"task":"Lookup"}'
                    )
                yield event

    def build():
        observer = guest.RepositoryHooks([])
        tools = observer.specialists([member])
        return Agent(
            model=Parent(),
            tools=tools,
            callback_handler=None,
            **guest.repository_options(observer),
        )

    with build() as agent:
        assert agent('Private parent context').stop_reason == 'interrupt'
        snapshot = json.loads(
            json.dumps(agent.take_snapshot(preset='session').to_dict())
        )
    from marie.executor.agent.repository_review import specialist_call

    bundle = {'members': [{'path': [member['id']]}]}
    assert specialist_call(snapshot, bundle, [])['task'] == 'Lookup'
    with pytest.raises(PermissionError, match='Unadmitted specialist'):
        specialist_call(snapshot, bundle, [str(uuid4())])
    (interrupt,) = snapshot['data']['interrupt_state']['interrupts']
    with build() as resumed:
        result = guest.resume_agent(
            resumed,
            {'snapshot': snapshot, 'interruptId': interrupt, 'evidence': 'Receipt 42'},
        )
    assert str(result).strip() == 'success'
    assert len(prompts) == 2
    assert prompts[-1]['toolResult']['content'] == [{'text': 'Receipt 42'}]


@pytest.mark.parametrize('approved', [None, True, False])
def test_managed_factory_tools(
    approved: bool | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import io
    import sys

    from marie.agent import package_runner

    module = 'studio_agent_' + 'a' * 64
    ident = str(uuid4())
    reviewed = approved is not None
    grants = [
        {'toolId': ident, 'binding': 'get_node_defaults', 'requireApproval': reviewed}
    ]
    manifest = {
        'schemaVersion': 2,
        'moduleName': module,
        'entryPoint': module,
        'factory': module + '.agent:build_agent',
        'modelId': 'saved',
        'tools': [{'toolId': ident, 'enabled': True, 'requireApproval': reviewed}],
    }

    def build_agent(*, model: Model, tools: list) -> Agent:
        print('developer output')
        return Agent(model=model, tools=tools, callback_handler=None)

    monkeypatch.setenv('MODEL_URL', 'http://example.invalid/v1')
    monkeypatch.setattr(package_runner, 'openai_model', lambda *a, **kw: ReviewModel())
    monkeypatch.setitem(
        sys.modules, module + '.agent', SimpleNamespace(build_agent=build_agent)
    )
    request = {
        'task': 'Find defaults',
        'session': 'null',
        'session_output_limit': 4000,
        'tools': tool_descriptors(grants),
    }

    def invoke() -> list[dict]:
        reply = json.dumps({'result': 'x' * 8000})
        monkeypatch.setattr(
            sys, 'stdin', io.StringIO(json.dumps(request) + '\n' + reply + '\n{}\n')
        )
        package_runner.run_package(manifest)
        streams = capsys.readouterr()
        assert 'developer output' in streams.err
        return [json.loads(line) for line in streams.out.splitlines()]

    if reviewed:
        (paused,) = invoke()
        snapshot = paused['checkpoint']
        call = pending_call(snapshot, grants)
        request['continuation'] = {
            'snapshot': snapshot,
            'interruptId': call['interrupt_id'],
            'approved': approved,
        }
    frames = invoke()
    if approved is not False:
        assert frames[0] == {
            'callId': 'lookup',
            'toolId': ident,
            'arguments': {'method': 'BRANCH'},
        }
    else:
        assert all('callId' not in frame for frame in frames)
    completed = json.loads(frames[-1]['result'])['data']
    assert 'system_prompt' not in completed
    messages = completed['messages']
    assert len(messages) == 4
    assert messages[1]['content'][0]['toolUse']['name'] == 'get_node_defaults'
    result = messages[2]['content'][0]['toolResult']
    assert result['status'] == ('error' if approved is False else 'success')
    assert 'x' * 8000 not in frames[-1]['result']
