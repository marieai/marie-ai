"""Check tool and approval boundaries for single agents and team members."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from deploy.marie_sandbox.tool_contract import InvalidToolArguments
from marie.agent import repository_tools as guest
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
