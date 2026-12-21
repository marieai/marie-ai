from uuid import uuid4

import pytest

pytest.importorskip('marie_workflow_examples')

from marie_workflow_examples.invoice.registrations import manifest

from marie.events.workflows import pinned_plan
from marie.query_planner.base import QueryPlanRegistry
from marie.query_planner.model import PlannerConf, QueryPlannersConf


@pytest.mark.parametrize(
    'binding,query,endpoint',
    [
        (
            'invoice-producer',
            'Prepare invoice note',
            'invoice_proposal_executor://invoice/propose',
        ),
        (
            'invoice-publish',
            'Publish approved invoice note',
            'invoice_proposal_executor://invoice/publish',
        ),
    ],
)
def test_registration_schedules_only_its_pinned_step(binding, query, endpoint):
    config = QueryPlannersConf(
        planners=[
            PlannerConf(
                name='invoice-proposal',
                py_module='marie_workflow_examples.invoice.planner',
            )
        ]
    )
    assert not QueryPlanRegistry.initialize_from_config(config)['failed']
    spec = manifest(uuid4(), uuid4(), 'checks', 'test')['targets'][binding]
    meta = QueryPlanRegistry.get_metadata(spec['planner'])
    assert meta is not None and meta.source_type == 'json'
    plan = pinned_plan(spec, str(uuid4()))
    (node,) = plan.nodes
    assert node.query_str == query
    assert node.definition.endpoint == endpoint
    assert node.dependencies == []
