"""Plan a scheduled log window as one leased CPU job."""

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


def query_planner_observability(planner_info: PlannerInfo, **kwargs: Any) -> QueryPlan:
    """Keep query rows and the Vector handoff inside one executor."""
    return QueryPlan(
        nodes=[
            Query(
                task_id=increment_uuid7str(
                    planner_info.base_id, planner_info.current_id
                ),
                query_str='PROCESS scheduled log window',
                dependencies=[],
                node_type=QueryType.COMPUTE,
                definition=ExecutorEndpointQueryDefinition(
                    endpoint='observability_executor://run_pipeline'
                ),
            )
        ]
    )
