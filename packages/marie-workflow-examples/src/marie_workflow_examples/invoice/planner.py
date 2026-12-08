"""Register the published producer definition on the scheduler fabric."""

import json
from importlib.resources import files

from marie.query_planner.base import QueryPlanRegistry

PLAN = json.loads(files(__package__).joinpath("plan.json").read_text())

existing = QueryPlanRegistry.get_metadata('invoice-proposal')
if existing is None:
    if not QueryPlanRegistry.register_from_json('invoice-proposal', PLAN, version='v1'):
        raise ValueError('Unable to register the invoice proposal planner')
elif existing.version != 'v1' or existing.plan_definition != PLAN:
    raise ValueError('A different invoice proposal planner is already registered')
