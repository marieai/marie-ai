"""Exercise a real SDK interrupt and restore it in an independent agent."""

import json
from uuid import uuid4

import pytest
from marie.agent import Agent
from marie.agent import repository_tools as guest
from strands.models import Model

from marie.executor.agent.repository_review import pending_call
from marie.executor.agent.repository_tools import call_repository_tool, tool_descriptors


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
            yield {'contentBlockDelta': {'delta': {'toolUse': {'input': '{"method":"BRANCH"}'}}}}
        yield {'contentBlockStop': {}}
        yield {'messageStop': {'stopReason': 'end_turn' if result else 'tool_use'}}


@pytest.mark.parametrize('approved', [True, False])
def test_fresh_agent_review(approved, monkeypatch):
    ident = str(uuid4())
    grants = [{'toolId': ident, 'binding': 'get_node_defaults', 'requireApproval': True}]
    descriptors = tool_descriptors(grants)
    calls = []

    def exchange(request):
        calls.append(request)
        return {'result': 'accepted'}

    def build():
        tools = guest.repository_tools([{'toolId': ident, 'enabled': True}], False, descriptors)
        return Agent(model=ReviewModel(), tools=tools, callback_handler=None,
                     **guest.repository_options(guest.RepositoryHooks(descriptors)))

    monkeypatch.setattr(guest, '_exchange', exchange)
    with build() as agent:
        result = agent('Find defaults')
        assert result.stop_reason == 'interrupt'
        snapshot = json.loads(json.dumps(agent.take_snapshot(preset='session').to_dict()))
    assert not calls
    call = pending_call(snapshot, grants)
    assert call['arguments'] == {'method': 'BRANCH'}
    with build() as new_agent:
        result = guest.resume_agent(new_agent, {
            'snapshot': snapshot, 'interruptId': call['interrupt_id'], 'approved': approved,
        })
        assert str(result).strip() == ('success' if approved else 'error')
    assert calls == ([{'callId': 'lookup', 'toolId': ident, 'arguments': {'method': 'BRANCH'}}] if approved else [])


@pytest.mark.parametrize('binding', ['file_read', 'file_edit', 'file_write', 'shell'])
def test_system_tools_never_run_on_worker(binding):
    assert tool_descriptors([{'binding': binding, 'toolId': str(uuid4())}])[0]['name'] == binding
    with pytest.raises(PermissionError):
        call_repository_tool(binding, {})
