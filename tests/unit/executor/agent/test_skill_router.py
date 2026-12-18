import json
import logging
from time import monotonic
from unittest.mock import AsyncMock

import pytest

from marie.executor.agent.repository_progress import AgentProgress
from marie.executor.agent.repository_tools import call_repository_tool
from marie.executor.agent.skill_router import SkillMatch, select_skill

SKILLS = {
    'invoice-review': 'Check invoice routing against the review threshold',
    'delivery-check': 'Read delivery details and compare shipment dates',
}


@pytest.fixture(autouse=True)
def backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('MARIE_SKILL_SEARCH', raising=False)


def test_match_only_current_assignments() -> None:
    task = 'Check INVOICE INV-123 against the threshold'
    match = select_skill(task, SKILLS)
    assert match and match.name == 'invoice-review'
    assert match.method == 'bm25' and match.score > 0
    assert select_skill(task, {'delivery': 'Read shipment dates'}) is None
    assert select_skill(task, {}) is None
    assert select_skill('what can you do for me?', SKILLS) is None
    assert select_skill('read', {'a1': 'read dates', 'a2': 'read costs'}) is None


def test_explicit_name_must_be_assigned() -> None:
    assert select_skill('  /delivery-check invoice', SKILLS) == SkillMatch(
        'delivery-check', 'explicit', None
    )
    assert select_skill('/unknown invoice', SKILLS) is None


def test_zvec_matches_current_assignments(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('zvec')
    monkeypatch.setenv('MARIE_SKILL_SEARCH', 'zvec')
    match = select_skill('Check invoice threshold', SKILLS)
    assert match and match.method == 'zvec' and match.name == 'invoice-review'
    assert select_skill('invoice', {'shipping': 'delivery'}) is None


async def test_metrics_exclude_task_and_skill_text() -> None:
    run = AgentProgress(logging.getLogger(__name__), skills=SKILLS)
    run.match = select_skill('invoice', SKILLS)
    run.boot_ms = 560
    run.ready_at = monotonic()
    await run.relay(AsyncMock(return_value=b'private response'), b'private task')
    metrics = run.metrics()
    assert metrics['skill']['name'] == 'invoice-review'
    assert metrics['bootMs'] == 560 and metrics['readyToModelMs'] >= 0
    assert len(metrics['modelMs']) == 1
    assert 'private' not in json.dumps(metrics)
    assert 'threshold' not in json.dumps(metrics)
    assert AgentProgress(run.logger).metrics() == {}


def test_compact_node_types_preserve_filtered_methods() -> None:
    args = {'vertical': 'finance'}
    full = call_repository_tool('get_node_types', args)
    compact = call_repository_tool('get_node_types', {**args, 'compact': True})
    assert compact['nodes'] == [node['method'] for node in full['nodes']]
    assert len(json.dumps(compact)) < len(json.dumps(full)) / 3
