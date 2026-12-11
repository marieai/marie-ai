from copy import deepcopy
from uuid import UUID, uuid4, uuid5

import pytest

from marie.query_planner.guardrail import GuardrailQueryDefinition
from marie.query_planner.jsonpath_evaluator import JSONPathEvaluator
from marie.query_planner.template import instantiate_query_plan


def node(
    name: str, dependencies: list[str], method: str = 'NOOP', **settings: object
) -> dict:
    return {
        'task_id': name,
        'query_str': name,
        'dependencies': dependencies,
        'definition': {'method': method, **settings},
    }


def test_run_local_ids_follow_control_flow_and_selectors() -> None:
    template = {
        'nodes': [
            node('source', []),
            node(
                'switch',
                ['source'],
                'SWITCH',
                switch_field="$.execution_results['source'].label",
                cases={'ok': ['branch']},
                default_case=['end'],
            ),
            node(
                'branch',
                ['switch'],
                'BRANCH',
                paths=[
                    {
                        'path_id': 'ok',
                        'target_node_ids': ['guard'],
                        'condition': {
                            'conditions': [
                                {
                                    'conditions': [
                                        {
                                            'jsonpath': '$.nodes.source.output.source',
                                            'value': 'source',
                                        }
                                    ]
                                }
                            ]
                        },
                    }
                ],
            ),
            node(
                'guard',
                ['branch'],
                'GUARDRAIL',
                input_source='$.nodes.source.output.source',
                context_source="$['nodes']['source','branch'].label",
                query_source='$.metadata.source',
                paths=[
                    {'path_id': 'pass', 'target_node_ids': ['end']},
                    {'path_id': 'fail', 'target_node_ids': []},
                ],
            ),
            node(
                'end',
                ['guard', 'switch'],
                params={'conditional_parent': 'guard', 'user_value': 'source'},
            ),
        ]
    }
    published = deepcopy(template)
    execution = str(uuid4())
    plan = instantiate_query_plan(template, execution, root_is_submission=True)
    source, switch, branch, guard, end = plan.nodes
    assert source.task_id == execution
    assert end.dependencies == [guard.task_id, switch.task_id]
    assert switch.definition.cases == {'ok': [branch.task_id]}
    assert switch.definition.default_case == [end.task_id]
    path = branch.definition.paths[0]
    assert path.target_node_ids == [guard.task_id]
    assert guard.definition.paths[0].target_node_ids == [end.task_id]
    assert end.definition.params == {
        'conditional_parent': guard.task_id,
        'user_value': 'source',
    }
    condition = path.condition.conditions[0].conditions[0]
    assert condition.value == 'source'
    source_result = {'label': 'ok', 'output': {'source': 'answer'}}
    context = {
        'nodes': {source.task_id: source_result, branch.task_id: {'label': 'branch'}},
        'execution_results': {source.task_id: source_result},
        'metadata': {'source': 'input'},
    }
    evaluate = JSONPathEvaluator().evaluate
    assert evaluate(switch.definition.switch_field, context) == 'ok'
    assert evaluate(condition.jsonpath, context) == 'answer'
    assert isinstance(guard.definition, GuardrailQueryDefinition)
    assert evaluate(guard.definition.input_source, context) == 'answer'
    assert evaluate(guard.definition.context_source, context) == ['ok', 'branch']
    assert evaluate(guard.definition.query_source, context) == 'input'
    assert plan == instantiate_query_plan(template, execution, root_is_submission=True)
    event_plan = instantiate_query_plan(template, execution, root_is_submission=False)
    assert [item.task_id for item in event_plan.nodes] == [
        str(uuid5(UUID(execution), item['task_id'])) for item in published['nodes']
    ]
    assert template == published


@pytest.mark.parametrize(
    'nodes',
    [
        [node('same', []), node('same', ['same'])],
        [node('first', []), node('second', [])],
    ],
)
def test_rejects_ambiguous_template_ids_or_roots(nodes: list[dict]) -> None:
    with pytest.raises(ValueError, match='unique task IDs and exactly one root'):
        instantiate_query_plan({'nodes': nodes}, str(uuid4()), root_is_submission=True)
