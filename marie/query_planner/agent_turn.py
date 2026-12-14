"""A scheduled agent turn belongs to one pending user message."""

from marie.executor.agent import AGENT_ENDPOINT
from marie.job.job_manager import increment_uuid7str
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    PlannerInfo,
    Query,
    QueryPlan,
)


def plan_agent_turn(planner_info: PlannerInfo) -> QueryPlan:
    """Compile a single default-agent job with no endpoint override."""
    meta = planner_info.metadata or {}
    params = meta.get('run_params')
    task = params.get('task') if isinstance(params, dict) else None
    if (
        meta.get('ref_type') != 'agent_turn'
        or meta.get('on')
        or not isinstance(task, str)
        or not task.strip()
        or len(task.encode()) > 16384
    ):
        raise ValueError('Invalid scheduled agent turn')
    return plan_agent_task(
        planner_info, task, endpoint=AGENT_ENDPOINT, label='Reply to agent thread'
    )


def plan_agent_task(
    planner_info: PlannerInfo, task: str, *, endpoint: str, label: str
) -> QueryPlan:
    """Build a single compute job for a planner-selected agent endpoint."""
    return QueryPlan(
        nodes=[
            Query(
                task_id=increment_uuid7str(
                    planner_info.base_id, planner_info.current_id
                ),
                query_str=label,
                definition=ExecutorEndpointQueryDefinition(
                    endpoint=endpoint, params={'task': task}
                ),
            )
        ]
    )
