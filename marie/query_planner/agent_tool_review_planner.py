from __future__ import annotations

from typing import Any

from marie.job.job_manager import increment_uuid7str
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    PlannerInfo,
    Query,
    QueryPlan,
    QueryType,
)

PLAN_ID = 'agent_tool_review'
ENDPOINT = 'agent_executor://agent/execute-reviewed'


def query_planner_agent_tool_review(
    planner_info: PlannerInfo, **kwargs: Any
) -> QueryPlan:
    """Run a task on an agent whose tool calls require a human decision."""
    metadata = planner_info.metadata or {}
    params = metadata.get('run_params') or {}
    task = params.get('task') if isinstance(params, dict) else None
    if not isinstance(task, str) or not task.strip():
        raise ValueError('agent_tool_review requires run_params.task')
    if set(params) != {'task'}:
        raise ValueError('agent_tool_review accepts only run_params.task')
    # The scheduler honors same-executor endpoint overrides on submitted plans.
    override = metadata.get('on') or ''
    if override.startswith('agent_executor://') and override != ENDPOINT:
        raise ValueError(f'agent_tool_review must dispatch to {ENDPOINT}')
    return QueryPlan(
        nodes=[
            Query(
                task_id=increment_uuid7str(
                    planner_info.base_id, planner_info.current_id
                ),
                query_str='Run agent with tool-call review',
                node_type=QueryType.COMPUTE,
                dependencies=[],
                definition=ExecutorEndpointQueryDefinition(
                    endpoint=ENDPOINT, params={'task': task}
                ),
            )
        ]
    )
