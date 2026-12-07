"""Plan a document-bound review for the dedicated Firecracker scheduler."""

from marie.job.job_manager import increment_uuid7str
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    PlannerInfo,
    Query,
    QueryPlan,
    QueryType,
)

QUEUE = 'invoice_tool_review'
DEPLOYMENT = 'firecracker_agent_executor'
REVIEW_ROUTE = '/agent/invoice-review'
CONSUMER_ROUTE = '/agent/consume-invoice-review'


def invoice_review_plan(info: PlannerInfo) -> QueryPlan:
    """Build the two nodes whose identities are bound at trusted admission."""
    if info.metadata:
        raise ValueError('Invoice admission does not accept planner overrides')
    nodes = []
    for label, route in [
        ('Review invoice', REVIEW_ROUTE),
        ('Consume invoice review', CONSUMER_ROUTE),
    ]:
        nodes.append(
            Query(
                task_id=increment_uuid7str(info.base_id, info.current_id),
                query_str=label,
                dependencies=[nodes[-1].task_id] if nodes else [],
                node_type=QueryType.COMPUTE,
                definition=ExecutorEndpointQueryDefinition(
                    endpoint=f'{DEPLOYMENT}:/{route}'
                ),
            )
        )
        info.current_id += 1
    return QueryPlan(nodes=nodes)
