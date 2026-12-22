"""Exercise the same plans from the generated package and the isolated host."""

from copy import deepcopy

import pytest
from marie.agent import build_composition
from strands import Agent
from strands.multiagent import Status

from tests.agent.reply_model import ReplyModel


def roster(*names: str) -> list[dict]:
    return [{'id': name, 'name': name, 'description': name} for name in names]


def swarm(**options):
    return build_composition(
        roster('Coder', 'Researcher', 'Reviewer', 'Architect'),
        {
            'kind': 'swarm',
            'entry': 'Researcher',
            'maxTransfers': 19,
            'maxTurns': 20,
            'timeout': 60,
            'memberTimeout': 10,
            'window': 8,
            'minUnique': 3,
            **options,
        },
        seconds=300,
    )


def test_sdk_entry_instance_and_limits():
    plan = swarm()
    peers = {
        name: Agent(name=name, model=ReplyModel('done'), callback_handler=None)
        for name in plan.members
    }
    peers['Researcher'].model = ReplyModel(
        {
            'name': 'handoff_to_agent',
            'input': {'agent_name': 'Coder', 'message': 'findings'},
        },
        'transferred',
    )
    native = plan.native_swarm(peers)
    assert native.max_handoffs == native.max_iterations == 20
    assert native.execution_timeout == 60 and native.node_timeout == 10
    assert native('investigate').status == Status.COMPLETED
    assert 'findings' in str(peers['Coder'].model.requests)
    assert not peers['Architect'].model.requests


def test_transfer_and_visit_budgets_are_independent():
    sequence = ['Researcher', 'Coder'] * 4
    assert swarm(maxTransfers=0).stop_reason(sequence[:1]) == 'maxTransfers'
    assert swarm(maxTurns=2, maxTransfers=3).stop_reason(sequence[:2]) == 'maxTurns'
    assert swarm(maxTurns=4, maxTransfers=1).stop_reason(sequence[:2]) == 'maxTransfers'
    assert swarm().stop_reason(sequence[:-1]) is None
    assert swarm().stop_reason(sequence) == 'repetition'
    assert swarm().stop_reason(sequence + ['Reviewer']) is None
    assert swarm(window=0, minUnique=0).stop_reason(sequence) is None


@pytest.mark.parametrize(
    'change',
    [
        {'maxTurns': 0},
        {'maxTransfers': -1},
        {'timeout': 900},
        {'memberTimeout': 61},
        {'minUnique': 5},
        {'window': 2},
        {'minUnique': 0},
        {'entry': 'missing'},
    ],
)
def test_reject_invalid_budget_or_entry(change):
    with pytest.raises(ValueError):
        swarm(**change)


def delivery():
    members = roster('draft', 'verdict', 'publish', 'manual', 'result')
    edges = [
        {'from': 'draft', 'to': 'verdict'},
        {
            'from': 'verdict',
            'to': 'draft',
            'when': {'field': 'decision', 'equals': 'revise'},
            'maxReturns': 1,
        },
        {
            'from': 'verdict',
            'to': 'publish',
            'when': {'field': 'decision', 'equals': 'accept'},
        },
        {
            'from': 'verdict',
            'to': 'manual',
            'when': {'field': 'decision', 'equals': 'review'},
        },
        {'from': 'manual', 'to': 'result'},
        {'from': 'publish', 'to': 'result'},
    ]
    graph = {
        'kind': 'graph',
        'inputs': ['draft'],
        'result': 'result',
        'edges': edges,
        'nodes': [{'id': m['id'], 'join': 'all', 'x': 0, 'y': 0} for m in members],
    }
    outputs = {
        'verdict': {
            'schema': {'properties': {'decision': {'type': ['string', 'null']}}}
        }
    }
    return members, graph, outputs


@pytest.mark.parametrize('revise', [False, True])
def test_active_join_with_revision_and_skipped_branch(revise):
    members, spec, outputs = delivery()
    plan = build_composition(members, spec, outputs=outputs)
    state = {}
    assert plan.ready(state) == {'draft': {}}
    if revise:
        plan.complete(state, 'draft', 'first', {})
        plan.complete(state, 'verdict', 'feedback', {'decision': 'revise'})
        assert plan.ready(state) == {'draft': {'verdict': 'feedback'}}
    plan.complete(state, 'draft', 'proposal', {})
    assert plan.ready(state) == {'verdict': {'draft': 'proposal'}}
    plan.complete(state, 'verdict', 'approved', {'decision': 'accept'})
    assert plan.ready(state) == {'publish': {'verdict': 'approved'}}
    plan.complete(state, 'publish', 'report', {})
    assert plan.ready(state) == {'result': {'publish': 'report'}}
    plan.complete(state, 'result', 'final', {})
    assert not plan.ready(state)


def test_unbounded_cycle_missing_route_and_exhaustion():
    members, spec, outputs = delivery()
    cycle = deepcopy(spec)
    del cycle['edges'][1]['maxReturns']
    with pytest.raises(ValueError):
        build_composition(members, cycle)
    with pytest.raises(ValueError):
        build_composition(members, spec, outputs={'verdict': 'text'})
    plan = build_composition(members, spec, outputs=outputs)
    state = {}
    plan.ready(state)
    with pytest.raises(ValueError, match='Missing route field'):
        plan.complete(state, 'verdict', '{}', {})
    plan.complete(state, 'verdict', 'feedback', {'decision': 'revise'})
    with pytest.raises(ValueError, match='budget exhausted'):
        plan.complete(state, 'verdict', 'feedback', {'decision': 'revise'})


@pytest.mark.parametrize('join', ['all', 'any'])
def test_join_policy_while_one_path_is_still_unresolved(join: str) -> None:
    members = roster('left', 'right', 'result')
    plan = build_composition(
        members,
        {
            'kind': 'graph',
            'inputs': ['left', 'right'],
            'result': 'result',
            'edges': [{'from': side, 'to': 'result'} for side in ('left', 'right')],
            'nodes': [{'id': m['id'], 'join': join, 'x': 0, 'y': 0} for m in members],
        },
    )
    state = {}
    assert set(plan.ready(state)) == {'left', 'right'}
    plan.complete(state, 'left', 'first', {})
    ready = plan.ready(state)
    if join == 'any':
        assert ready['result'] == {'left': 'first'}
        plan.complete(state, 'result', 'done', {})
    else:
        assert 'result' not in ready
    plan.complete(state, 'right', 'second', {})
    if join == 'all':
        assert plan.ready(state) == {'result': {'left': 'first', 'right': 'second'}}
        plan.complete(state, 'result', 'done', {})
    assert not plan.ready(state)


def test_descriptions_are_detached_from_the_execution_plan() -> None:
    members, graph, outputs = delivery()
    for plan in (build_composition(members, graph, outputs=outputs), swarm()):
        snapshot = plan.describe()
        assert snapshot['composition'] == plan.spec
        assert snapshot['members'] == list(plan.members.values())
        snapshot['members'][0]['name'] = 'edited'
        snapshot['composition']['kind'] = 'changed'
        assert plan.describe()['members'][0]['name'] != 'edited'
        assert plan.spec['kind'] in {'graph', 'swarm'}
