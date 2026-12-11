"""Bind a published plan's node references to one scheduler execution."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any
from uuid import UUID, uuid5

from marie.query_planner.base import QueryPlan

_RESULT_SELECTOR = re.compile(
    r"""(?P<collection>
        \$ \. (?:nodes|execution_results)
        | \$ \[ (?:'nodes'|"nodes"|'execution_results'|"execution_results") \]
    )
    (?:
        \. (?P<field>[\w-]+)
        | \[ (?P<fields>(?:'[^']*'|"[^"]*")(?:\s*,\s*(?:'[^']*'|"[^"]*"))*) \]
    )""",
    re.VERBOSE,
)


def _bind_selector(selector: str, ids: dict[str, str]) -> str:
    # Only the field directly under a result collection names a task. Subsequent
    # fields, filters and literal comparison values belong to the user's data.
    match = _RESULT_SELECTOR.match(selector)
    if not match:
        return selector
    collection, field, fields = match.groups()
    if field is not None:
        if field not in ids:
            return selector
        lookup = f"'{ids[field]}'"
    else:
        lookup = re.sub(
            r"""(['"])(.*?)\1""",
            lambda m: f"'{ids[m[2]]}'" if m[2] in ids else m[0],
            fields,
        )
    return f'{collection}[{lookup}]' + selector[match.end() :]


def _bind_condition(condition: dict[str, Any], ids: dict[str, str]) -> None:
    if 'jsonpath' in condition:
        condition['jsonpath'] = _bind_selector(condition['jsonpath'], ids)
    for child in condition.get('conditions', []):
        _bind_condition(child, ids)


def instantiate_query_plan(
    template: dict[str, Any], execution_id: str, *, root_is_submission: bool
) -> QueryPlan:
    """Create stable job IDs for a run while preserving the published definition."""
    nodes = deepcopy(template['nodes'])
    namespace = UUID(execution_id)
    ids = {node['task_id']: str(uuid5(namespace, node['task_id'])) for node in nodes}
    roots = [node['task_id'] for node in nodes if not node.get('dependencies')]
    if len(ids) != len(nodes) or len(roots) != 1:
        raise ValueError('Workflow requires unique task IDs and exactly one root')
    if root_is_submission:
        ids[roots[0]] = execution_id

    for node in nodes:
        node['task_id'] = ids[node['task_id']]
        node['dependencies'] = [ids[dep] for dep in node.get('dependencies', [])]
        definition = node.get('definition') or {}
        for path in definition.get('paths') or []:
            path['target_node_ids'] = [
                ids[target] for target in path.get('target_node_ids', [])
            ]
            if condition := path.get('condition'):
                _bind_condition(condition, ids)
        if cases := definition.get('cases'):
            definition['cases'] = {
                key: [ids[target] for target in targets]
                for key, targets in cases.items()
            }
        if targets := definition.get('default_case'):
            definition['default_case'] = [ids[target] for target in targets]
        for key in ('input_source', 'context_source', 'query_source', 'switch_field'):
            if selector := definition.get(key):
                definition[key] = _bind_selector(selector, ids)
        params = definition.get('params') or {}
        if (
            isinstance(params.get('conditional_parent'), str)
            and params['conditional_parent'] in ids
        ):
            params['conditional_parent'] = ids[params['conditional_parent']]
    return QueryPlan.model_validate({'nodes': nodes})
