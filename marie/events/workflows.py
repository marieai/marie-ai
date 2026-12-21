"""Materialize the registered definition with execution-local node identities."""

from __future__ import annotations

from marie.events.targets import TargetRejected, _digest
from marie.query_planner.base import QueryPlan, QueryPlanRegistry
from marie.query_planner.template import instantiate_query_plan


def pinned_plan(binding: dict, execution_id: str) -> QueryPlan:
    meta = QueryPlanRegistry.get_metadata(binding['planner'])
    if not meta or meta.source_type != 'json' or not meta.plan_definition:
        raise TargetRejected('Published workflow definition is unavailable')
    if (
        str(meta.version) != str(binding['revision'])
        or _digest(meta.plan_definition) != binding['plan_sha256']
    ):
        raise TargetRejected('Published workflow revision changed')
    try:
        return instantiate_query_plan(
            meta.plan_definition, execution_id, root_is_submission=False
        )
    except (KeyError, ValueError) as error:
        raise TargetRejected(
            'Published workflow has an invalid execution graph'
        ) from error
