"""Materialize the registered definition with execution-local node identities."""

from __future__ import annotations

from copy import deepcopy
from uuid import UUID, uuid5

from marie.events.targets import TargetRejected, _digest
from marie.query_planner.base import QueryPlan, QueryPlanRegistry


def pinned_plan(
    binding: dict, execution_id: str, payload: dict, delivery_id: str
) -> QueryPlan:
    if binding['type'] == 'agent':
        from marie.executor.agent.plugin_models import AgentPluginRequest

        try:
            request = AgentPluginRequest(
                agent_ref=binding['agent_ref'],
                input=payload,
                idempotency_key=delivery_id,
            )
        except ValueError as error:
            raise TargetRejected(
                'Agent input is not accepted by its execution profile'
            ) from error
        return QueryPlan.model_validate(
            {
                'nodes': [
                    {
                        'task_id': str(uuid5(UUID(execution_id), 'agent')),
                        'query_str': 'Run registered agent',
                        'definition': {
                            'method': 'EXECUTOR_ENDPOINT',
                            'endpoint': 'agent_executor://agent/run',
                            'params': request.model_dump(
                                mode='json', exclude_none=True
                            ),
                        },
                    }
                ]
            }
        )
    meta = QueryPlanRegistry.get_metadata(binding['planner'])
    if not meta or meta.source_type != 'json' or not meta.plan_definition:
        raise TargetRejected('Published workflow definition is unavailable')
    if (
        str(meta.version) != str(binding['revision'])
        or _digest(meta.plan_definition) != binding['plan_sha256']
    ):
        raise TargetRejected('Published workflow revision changed')
    plan = deepcopy(meta.plan_definition)
    nodes = plan['nodes']
    ids = {n['task_id']: str(uuid5(UUID(execution_id), n['task_id'])) for n in nodes}
    if len(ids) != len(nodes) or sum(not n.get('dependencies') for n in nodes) != 1:
        raise TargetRejected('Workflow requires unique task IDs and exactly one root')
    for node in nodes:
        node['task_id'] = ids[node['task_id']]
        node['dependencies'] = [ids[x] for x in node.get('dependencies', [])]
        definition = node['definition']
        for path in definition.get('paths', []):
            path['target_node_ids'] = [ids[x] for x in path['target_node_ids']]
        if 'cases' in definition:
            definition['cases'] = {
                k: [ids[x] for x in v] for k, v in definition['cases'].items()
            }
        if definition.get('default_case'):
            definition['default_case'] = [ids[x] for x in definition['default_case']]
    return QueryPlan.model_validate(plan)
