"""Exercise the same Strands lifecycle as a fresh sandbox for each turn."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from marie.agent.turn_session import TurnSession
from strands import Agent

from marie.executor.agent.agent_turn import CHECKPOINT_LIMIT, AgentTurn
from tests.agent.reply_model import ReplyModel


def turn(session: str = 'null') -> AgentTurn:
    return AgentTurn(
        uuid4(), uuid4(), uuid4(), SimpleNamespace(binding_digest='test'), session
    )


def invoke(session: str, counter: int) -> dict:
    store = TurnSession(session)
    with Agent(
        model=ReplyModel('ok'),
        system_prompt=f'Current instructions {counter}',
        callback_handler=None,
        **store.options(),
    ) as agent:
        assert agent.system_prompt == f'Current instructions {counter}'
        assert agent.state.get('counter') == (counter - 1 or None)
        agent.state.set('counter', counter)
        agent('next')
        return store.completed('next')


def test_state_across_fresh_workers_and_repeated_prompts() -> None:
    previous = 'null'
    for counter in (1, 2, 3):
        worker = turn(previous)
        result = invoke(previous, counter)
        assert len(result['data']['messages']) == 2
        assert 'system_prompt' not in result['data']
        assert worker.accept(json.dumps(result), 'next') == 'ok'
        saved = json.loads(worker._checkpoint('ok')[0])
        assert len(saved['data']['messages']) == 2 * counter
        assert saved['data']['state']['counter'] == counter
        assert 'conversation_manager_state' in saved['data']
        assert 'model_state' in saved['data']
        saved.pop('owner')
        previous = json.dumps(saved)
    assert invoke('null', 1)['data']['state']['counter'] == 1


def test_skill_activation_requires_an_assigned_skill_and_strands_state() -> None:
    from strands.vended_plugins.skills import AgentSkills, Skill

    store = TurnSession('null')
    skill = Skill(name='receipt-check', description='Check a receipt', instructions='Verify the date.')
    with Agent(
        model=ReplyModel({'name': 'skills', 'input': {'skill_name': skill.name}}, 'ok'),
        plugins=[AgentSkills(skills=[skill], strict=True)],
        callback_handler=None,
        **store.options(),
    ) as agent:
        agent('check')
        snapshot = store.completed('check')
    worker = turn()
    worker.skills = (skill.name,)
    assert worker.accept(json.dumps(snapshot), 'check') == 'ok'
    assert worker.calls == [{
        'tool_call_id': 'test-call',
        'tool_name': 'skill:receipt-check',
        'tool_success': True,
    }]
    snapshot['data']['state'] = {}
    worker.accept(json.dumps(snapshot), 'check')
    assert worker.calls[0]['tool_success'] is False


def test_old_checkpoint_and_guarded_reply() -> None:
    old = invoke('null', 1)
    old['data'] = {'messages': old['data']['messages']}
    saved = json.dumps(old)
    result = invoke(saved, 1)
    worker = turn(saved)
    worker.accept(json.dumps(result), 'next')
    cleaned = json.loads(worker._checkpoint('redacted')[0])['data']
    assert list(cleaned) == ['messages']
    assert len(cleaned['messages']) == 4
    assert cleaned['messages'][-1]['content'] == [{'text': 'redacted'}]


@pytest.mark.parametrize(
    'bad',
    [
        {'system_prompt': 'override'},
        {'interrupt_state': {'activated': True}},
        {'state': 5},
        {'conversation_manager_state': {}},
    ],
)
def test_reject_untrusted_session_fields(bad: dict) -> None:
    snapshot = invoke('null', 1)
    snapshot['data'].update(bad)
    with pytest.raises(ValueError):
        turn().accept(json.dumps(snapshot), 'next')
    with pytest.raises(ValueError):
        TurnSession(json.dumps(snapshot))


def test_state_does_not_silently_overflow() -> None:
    snapshot = invoke('null', 1)
    snapshot['data']['state']['payload'] = 'x' * CHECKPOINT_LIMIT
    worker = turn()
    worker.accept(json.dumps(snapshot), 'next')
    with pytest.raises(ValueError, match='checkpoint'):
        worker._checkpoint('ok')


def test_restore_manager_and_model_state_and_discard_rewritten_state() -> None:
    first = invoke('null', 1)
    data = first['data']
    data['conversation_manager_state']['removed_message_count'] = 8
    data['model_state'] = {'cursor': 'prior'}
    session = json.dumps(first)
    next_turn = invoke(session, 2)
    assert next_turn['data']['conversation_manager_state']['removed_message_count'] == 8
    assert next_turn['data']['model_state'] == {'cursor': 'prior'}
    next_turn['data']['model_state'] = {'cursor': 'unapproved'}
    worker = turn(session)
    worker.accept(json.dumps(next_turn), 'next')
    blob, _ = worker._checkpoint('guarded')
    saved = json.loads(blob)['data']
    assert saved['state'] == {'counter': 1}
    assert saved['model_state'] == {'cursor': 'prior'}
    assert b'unapproved' not in blob


def test_search_details_stay_out_of_model_history_and_guarded_replies() -> None:
    worker = turn()
    worker.claim.claim_input = SimpleNamespace(run_attempt_id=uuid4())
    worker.accept(json.dumps(invoke('null', 1)), 'next')
    searches = [{'callId': 'id', 'search': {'query': 'private search'}}]
    worker.attach_searches(searches)
    saved = json.loads(worker._checkpoint('ok')[0])
    assert saved['compositionTurns'][0]['searches'] == searches
    assert 'private search' not in json.dumps(saved['data'])
    guarded, _ = worker._checkpoint('blocked')
    assert b'private search' not in guarded


def test_completed_file_keeps_attachment_id_and_discards_python_from_model_history() -> None:
    worker = turn()
    snapshot = invoke('null', 1)
    steps = []
    for name, args, result in (
        ('execute_python', {'code': 'print(42)'}, 'large output'),
        ('publish_artifact', {'name': 'a.txt'}, 'file identifier'),
    ):
        steps.extend([
            {'role': 'assistant', 'content': [{'toolUse': {
                'name': name, 'toolUseId': name, 'input': args,
            }}]},
            {'role': 'user', 'content': [{'toolResult': {
                'toolUseId': name, 'status': 'success', 'content': [{'text': result}],
            }}]},
        ])
    snapshot['data']['messages'][1:1] = steps
    worker.accept(json.dumps(snapshot), 'next')
    worker.artifacts['publish_artifact'] = ({'name': 'a.txt'}, b'42')
    raw, calls = worker._checkpoint('ok')
    assert len(calls) == 2
    assert b'file identifier' in raw
    assert b'print(42)' not in raw and b'large output' not in raw
    assert len(json.loads(raw)['data']['messages']) == 4
    assert b'file identifier' not in worker._checkpoint('redacted')[0]


def test_completed_turn_excludes_provider_reasoning_and_preserves_board_receipts() -> None:
    from marie.agent.turn_session import completed_turn

    reasoning = {'reasoningContent': {'reasoningText': {'text': 'private marker'}}}
    call = {'toolUseId': 'write', 'name': 'board_note', 'input': {'body': 'East gate'}}
    result = {'toolUseId': 'write', 'status': 'success', 'content': [{'text': 'posted'}]}
    snapshot = {
        'scope': 'agent',
        'schema_version': '1.0',
        'data': {
            'messages': [
                {'role': 'user', 'content': [{'text': 'pickup'}]},
                {'role': 'assistant', 'content': [reasoning, {'toolUse': call}]},
                {'role': 'user', 'content': [{'toolResult': result}]},
                {'role': 'assistant', 'content': [reasoning, {'text': 'Done'}]},
            ]
        },
    }
    exported = json.dumps(completed_turn(snapshot, 'pickup'))
    assert 'private marker' not in exported
    worker = turn()
    assert worker.accept(exported, 'pickup') == 'Done'
    assert worker.calls == [
        {'tool_call_id': 'write', 'tool_name': 'board_note', 'tool_success': True}
    ]

    snapshot['data']['messages'][-1]['content'] = [reasoning]
    with pytest.raises(ValueError, match='Invalid message content'):
        worker.accept(json.dumps(completed_turn(snapshot, 'pickup')), 'pickup')
