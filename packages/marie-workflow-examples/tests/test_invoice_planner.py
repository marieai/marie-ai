from uuid import uuid4

import pytest

pytest.importorskip('marie_workflow_examples')

from marie.events.workflows import pinned_plan
from marie.query_planner.base import QueryPlanRegistry
from marie.query_planner.model import PlannerConf, QueryPlannersConf


def test_producer_registration_can_only_schedule_the_proposal():
    config = QueryPlannersConf(
        planners=[
            PlannerConf(
                name='invoice-proposal',
                py_module='marie_workflow_examples.invoice.planner',
            )
        ]
    )
    assert not QueryPlanRegistry.initialize_from_config(config)['failed']
    meta = QueryPlanRegistry.get_metadata('invoice-proposal')
    assert meta is not None and meta.source_type == 'json'
    from marie_workflow_examples.invoice.planner import PLAN

    from marie.events.targets import _digest

    execution = str(uuid4())
    plan = pinned_plan(
        {
            'type': 'dag',
            'planner': 'invoice-proposal',
            'revision': 'v1',
            'plan_sha256': _digest(PLAN),
        },
        execution,
        {},
        str(uuid4()),
    )
    (node,) = plan.nodes
    assert node.query_str == 'Prepare invoice note'
    assert node.definition.endpoint == 'invoice_proposal_executor://invoice/propose'
    assert node.dependencies == []
