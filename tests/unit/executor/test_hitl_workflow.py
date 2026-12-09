import os
from uuid import uuid4

import pytest
from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.hitl import HitlApprovalExecutor, HitlRouterExecutor
from marie.query_planner.base import Query, QueryPlan
from marie.query_planner.hitl import (
    HitlApprovalQueryDefinition,
    HitlCorrectionQueryDefinition,
    HitlRouterQueryDefinition,
)
from marie.query_planner.mapper import JobMetadata
from marie.scheduler.models import WorkInfo
from marie.scheduler.planner_util import query_plan_work_items


def test_legacy_only_worker_requires_scheduler_connection(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(('DATABASE_', 'POSTGRES_')):
            monkeypatch.delenv(name)
    monkeypatch.setenv('MARIE_STUDIO_DB_HOST', 'old-studio.invalid')
    with pytest.raises(ValueError, match='DATABASE_URL or db_config'):
        HitlApprovalExecutor()


@pytest.mark.parametrize(
    ('kind', 'definition'),
    [
        (
            'approval',
            HitlApprovalQueryDefinition(title='Review', params={'title': 'override'}),
        ),
        (
            'correction',
            HitlCorrectionQueryDefinition(title='Correct', correction_type='text'),
        ),
        ('router', HitlRouterQueryDefinition(params={'confidence': 0.8})),
    ],
)
def test_typed_request_survives_scheduler_materialization(
    kind, definition, monkeypatch
):
    node = Query(task_id=str(uuid4()), query_str='Review', definition=definition)
    route = f'hitl_{kind}_executor://hitl/{kind}'
    job = WorkInfo.model_construct(
        id=str(uuid4()),
        name='test',
        data={'metadata': {'on': f'hitl_{kind}_executor://different'}},
    )
    monkeypatch.setattr(
        'marie.scheduler.planner_util.query_planner', lambda _: QueryPlan(nodes=[node])
    )
    monkeypatch.setattr('marie.scheduler.planner_util.plan_to_yaml', lambda _: None)
    _, (work,) = query_plan_work_items(job)
    assert work.data['metadata']['on'] == route
    assert work.data['metadata']['op_params']['hitl'] == definition.model_dump(
        mode='json'
    )


def test_typed_endpoint_cannot_be_remapped():
    node = Query(
        task_id=str(uuid4()),
        query_str='Review',
        definition=HitlApprovalQueryDefinition(
            title='Review', endpoint='hitl_router_executor://hitl/router'
        ),
    )
    with pytest.raises(ValueError, match='endpoint'):
        JobMetadata.from_task(node, 'test')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('confidence', 'decision'),
    [
        (0.99, 'auto_approve'),
        (0.85, 'human_review'),
        (None, 'human_review'),
        (0.1, 'reject'),
    ],
)
async def test_router_returns_normal_scheduler_result_without_documents(
    confidence, decision
):
    definition = HitlRouterQueryDefinition(
        below_threshold_action='reject', params={'confidence': confidence}
    )
    node = Query(task_id=str(uuid4()), query_str='Route', definition=definition)
    meta = JobMetadata.from_task(node, 'test').metadata
    executor = HitlRouterExecutor()
    output = await executor.router(
        DocList[TextDoc](),
        parameters={'confidence': 0.99, 'payload': {'op_params': meta.op_params}},
    )
    assert output['job_output']['routing_decision'] == decision


@pytest.mark.asyncio
@pytest.mark.parametrize("planner", ["mock_hitl_router", "mock_hitl_complete_workflow"])
async def test_router_paths_select_only_the_intended_work(planner):
    from marie.query_planner import mock_plans
    from marie.query_planner.base import PlannerInfo, QueryPlanRegistry
    from marie.scheduler.branch_evaluator import (
        BranchEvaluationContext,
        BranchEvaluator,
    )

    plan = QueryPlanRegistry.get(planner)(
        PlannerInfo(name=planner, base_id=str(uuid4()))
    )
    router = next(n for n in plan.nodes if n.definition.method == "HITL_ROUTER")
    (switch,) = [n for n in plan.nodes if router.task_id in n.dependencies]
    evaluator = BranchEvaluator()
    for outcome in ("reject", "auto_approve", "human_review"):
        ctx = BranchEvaluationContext(
            WorkInfo.model_construct(id=switch.task_id, data={}),
            plan,
            switch,
            execution_results={router.task_id: {"routing_decision": outcome}},
        )
        assert (
            await evaluator.evaluate_switch(switch.definition, ctx)
            == switch.definition.cases[outcome]
        )
    assert {n.task_id for n in plan.nodes if switch.task_id in n.dependencies} == {
        ids[0] for ids in switch.definition.cases.values()
    }
