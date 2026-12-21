"""Register the published invoice workflows on the scheduler fabric."""

import json
from importlib.resources import files

from marie.query_planner.base import QueryPlanRegistry

for name, filename in (
    ('invoice-proposal', 'plan.json'),
    ('invoice-publication', 'publication-plan.json'),
):
    definition = json.loads(files(__package__).joinpath(filename).read_text())
    existing = QueryPlanRegistry.get_metadata(name)
    if existing is None:
        if not QueryPlanRegistry.register_from_json(name, definition, version='v1'):
            raise ValueError(f'Unable to register {name}')
    elif existing.version != 'v1' or existing.plan_definition != definition:
        raise ValueError(f'A different definition of {name} is already registered')
