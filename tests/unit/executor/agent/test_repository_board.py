"""Check tool and approval boundaries for single agents and team members."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from marie.agent import repository_tools as guest

from deploy.marie_sandbox.tool_contract import InvalidToolArguments
from marie.executor.agent.repository_board import board_grants, board_id
from marie.executor.agent.repository_review import ToolReview
from marie.executor.agent.repository_tools import (
    tool_descriptors,
    validate_repository_tool_arguments,
)


def test_scoped_grants_and_member_approval() -> None:
    root = board_grants(False)
    item = SimpleNamespace(claim=SimpleNamespace(claim_input=None))
    review = ToolReview(item, root, None)
    review.board = uuid4()
    review.visits.append({'member': {'grants': [], 'reviewAllTools': True}})
    assert all(g['requireApproval'] for g in review.grants)
    descriptors = tool_descriptors(review.grants)
    assert all(d['requireApproval'] for d in descriptors)
    proxies = guest.repository_tools([], False, descriptors)
    assert {tool.tool_name for tool in proxies} == {
        'board_read',
        'board_publish',
        'board_note',
    }
    review.board = None
    assert review.grants == []
    assert all(not g['requireApproval'] for g in root)


def test_board_hint_and_argument_boundaries() -> None:
    ident = uuid4()
    assert board_id('{"boardId":"%s"}' % ident) is None
    assert board_id('{"protocol":"marie.blackboard","boardId":"%s"}' % ident) == ident
    validate_repository_tool_arguments(
        'board_publish', {'key': 'event.a', 'value': 'new'}
    )
    for name, inputs in [
        ('board_read', {'boardId': str(ident)}),
        ('board_note', {'body': 'hello', 'author': 'source'}),
        ('board_note', {'body': 'a' * 601}),
        ('board_publish', {'key': 'bad key', 'value': 'new'}),
    ]:
        with pytest.raises(InvalidToolArguments):
            validate_repository_tool_arguments(name, inputs)


def test_board_grants_do_not_displace_saved_tools() -> None:
    from deploy.marie_sandbox.tool_contract import validate_descriptors

    saved = [
        {
            'toolId': str(uuid4()),
            'name': f'tool_{i}',
            'description': 'Example',
            'inputSchema': {'type': 'object'},
        }
        for i in range(33)
    ]
    board = tool_descriptors(board_grants(False))
    validate_descriptors(saved[:32] + board)
    with pytest.raises(ValueError):
        validate_descriptors(saved + board)


@pytest.mark.asyncio
@pytest.mark.parametrize('swarm', [False, True])
async def test_graph_and_swarm_members_receive_scoped_tools(
    monkeypatch: pytest.MonkeyPatch, swarm: bool
) -> None:
    import json
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, Mock

    from marie.agent_composition import GraphPlan, SwarmPlan

    from marie.executor.agent import repository_specialists as specialists
    from marie.executor.agent.repository_composition import CompositionRun

    tx = SimpleNamespace(transaction=nullcontext)
    worker = SimpleNamespace(pool=SimpleNamespace(acquire=lambda: nullcontext(tx)))
    member_id, other_id = str(uuid4()), str(uuid4())
    member = {
        'path': [member_id],
        'agentId': str(uuid4()),
        'grants': [],
        'manifestDigest': 'digest',
        'name': 'Writer',
    }
    claim = SimpleNamespace(organization_id=uuid4(), job_id=uuid4())
    item = SimpleNamespace(
        claim=SimpleNamespace(claim_input=claim),
        binding=SimpleNamespace(
            target=SimpleNamespace(agent_id=uuid4(), manifest_digest='digest')
        ),
    )
    review = ToolReview(item, board_grants(False), None, {'members': [member]})
    review.board = uuid4()
    review.visits.append({'member': member, 'task': 'Use the board', 'id': 'visit'})
    run = object.__new__(CompositionRun)
    run.review, run.worker = review, worker
    run.plan = Mock(spec=SwarmPlan if swarm else GraphPlan)
    run.roster = {member_id: member, other_id: {'name': 'Checker'}}
    run.metadata = {
        'ref_type': 'agent_turn',
        'ref_id': str(uuid4()),
        'op_params': {'task': 'input'},
        'fabric_group_id': 'test',
        'agent_member_bundle': {'digest': 'pin'},
    }
    monkeypatch.setattr(
        specialists, 'authorized_package', AsyncMock(return_value='digest')
    )
    monkeypatch.setattr(
        specialists, 'load_member_package', AsyncMock(return_value=(b'{}', b'', []))
    )
    payload, _ = await run._segment()
    proxies = guest.repository_tools([], False, json.loads(payload)['tools'])
    names = {tool.tool_name for tool in proxies}
    assert names == {'board_read', 'board_publish', 'board_note'} | (
        {'handoff_to_agent'} if swarm else set()
    )
    assert not member['grants']


@pytest.mark.asyncio
async def test_repeated_turns_keep_distinct_private_events() -> None:
    import json
    from unittest.mock import AsyncMock

    from marie.executor.agent.repository_board import board_prompt, call_board

    tx = AsyncMock()
    ident = str(uuid4())
    role = 'participant:' + ident
    board = {
        'config': {
            'id': str(uuid4()),
            'reference': 'Private case',
            'input': {'amount': 10, 'approved': False},
            'protocol': 'events',
            'participants': [{'id': ident}],
        },
        'entries': [],
        'jobs': [],
        'members': {},
    }
    context = (board, role)
    args = {'key': 'pickup.slot', 'value': 'Private slot'}
    for _ in range(2):
        turn = uuid4()
        receipt = await call_board(
            tx, context, 'board_publish', args, turn, '', 'first', attempt=uuid4()
        )
        board['entries'].extend(tx.execute.await_args.args[1].obj)
        assert (
            await call_board(tx, context, 'board_publish', args, turn, '', 'retry')
            == receipt
        )
        changed = await call_board(
            tx,
            context,
            'board_publish',
            {**args, 'value': 'Reworded'},
            turn,
            '',
            'after-restart',
            attempt=uuid4(),
        )
        assert 'previous attempt' in changed['error']
    first, second = board['entries']
    assert first['id'] != second['id']
    assert [first['sequence'], second['sequence']] == [1, 2]
    assert first['event']['data'] == {'key': 'pickup.slot'}
    assert 'Private' not in json.dumps(first['event'])
    assert tx.execute.await_count == 2

    for i in range(40):
        board['entries'].append(
            {
                'kind': 'note',
                'id': str(uuid4()),
                'body': 'x' * 600,
                'author': role,
                'sequence': i + 3,
            }
        )
    current = uuid4()
    task = json.dumps({'boardId': board['config']['id'], 'triggerId': first['id']})
    board['jobs'].append(
        {
            'role': role,
            'task': task,
            'turnId': str(current),
            'inputs': [first['id']],
            'sequence': 1,
        }
    )
    recent = await call_board(tx, context, 'board_read', {}, current, '', 'read')
    assert recent['omitted'] >= 2
    prompt = json.loads(board_prompt(context, current, task))
    assert prompt['trigger']['value'] == args['value']
    assert prompt['trigger']['sequence'] == 1
    assert prompt['reference'] == 'Private case'
    assert prompt['input'] == {'amount': 10, 'approved': False}
    with pytest.raises(PermissionError):
        board_prompt(context, current, 'wrong task')
    board['entries'].pop(0)
    with pytest.raises(PermissionError):
        board_prompt(context, current, task)


@pytest.mark.asyncio
async def test_evidence_revision_is_private_and_append_only() -> None:
    from unittest.mock import AsyncMock

    from marie.executor.agent.repository_board import call_board

    tx = AsyncMock()
    a, b = str(uuid4()), str(uuid4())
    board = {
        'config': {
            'protocol': 'events',
            'id': str(uuid4()),
            'participants': [{'id': a}, {'id': b}],
        },
        'members': {},
        'entries': [],
    }

    async def write(agent: str, **args: object) -> dict:
        validate_repository_tool_arguments('board_publish', args)
        result = await call_board(
            tx,
            (board, 'participant:' + agent),
            'board_publish',
            args,
            uuid4(),
            '',
            'write',
        )
        if 'posted' in result:
            board['entries'].extend(tx.execute.await_args.args[1].obj)
        return result

    initial = await write(
        a, key='cause', category='hypothesis', value='Traffic spike', confidence=0.3
    )
    evidence = await write(
        b, key='gpu', category='evidence', value='Two nodes down', evidence=['GPU-7']
    )
    change = dict(
        key='diagnosis',
        category='hypothesis',
        value='Lost capacity',
        revises=initial['posted'],
        related=[evidence['posted']],
        confidence=0.85,
        status='confirmed',
    )
    assert 'error' in await write(b, **change)
    assert 'error' in await write(a, **{**change, 'related': [str(uuid4())]})
    assert 'posted' in await write(a, **change)
    assert 'error' in await write(a, **change)
    posts = (
        await call_board(
            tx, (board, 'participant:' + b), 'board_read', {}, uuid4(), '', 'read'
        )
    )['entries']
    assert len(posts) == 3 and posts[0]['status'] == 'superseded'
    assert posts[2]['confidence'] == 0.85 and posts[2]['createdAt']
    assert board['entries'][2]['event']['data'] == {'key': 'diagnosis'}

    task = await write(a, key='claim.mismatch', category='task', value='Check page 44')
    outcome = dict(
        key='claim.verified',
        category='outcome',
        value='Balanced',
        resolves=task['posted'],
    )
    assert 'error' in await write(b, **outcome)
    assert 'posted' in await write(a, **outcome)
    assert 'error' in await write(a, **outcome)
    latest = await call_board(
        tx, (board, 'participant:' + b), 'board_read', {}, uuid4(), '', 'read'
    )
    assert latest['entries'][-2]['status'] == 'resolved'
