import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from marie.query_planner.agent_builder import PlanDraft, QueryPlanBuilderAgent
from marie.query_planner.agent_tools import validate_query_plan
from tests.agent.reply_model import ReplyModel


def test_plans_use_native_structured_output_and_isolated_snapshots() -> None:
    plan = {
        "nodes": [
            {
                "task_id": "start",
                "query_str": "Begin",
                "definition": {"method": "START_END"},
            }
        ]
    }
    model = ReplyModel(
        {
            "name": "PlanDraft",
            "input": {"plan": plan, "reasoning": "Begin", "changes": ["Updated"]},
        }
    )
    builder = QueryPlanBuilderAgent(model)
    generated = builder.generate_plan("first job")
    assert generated["success"], generated["error"]
    assert generated["plan"] == plan
    conversation_id = generated["conversation_id"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(builder.refine_plan, plan, feedback, conversation_id)
            for feedback in ("review", "approve")
        ]
        for future in futures:
            assert future.result()["changes"] == ["Updated"]

    assert len(model.requests[2]) > len(model.requests[1]) > len(model.requests[0])
    assert builder.generate_plan("other job")["success"]
    assert len(model.requests[-1]) == 1
    builder.clear_conversation(conversation_id)
    assert builder.generate_plan("fresh job", conversation_id=conversation_id)[
        "success"
    ]
    assert len(model.requests[-1]) == 1


def test_generated_and_refined_plans_must_pass_graph_validation() -> None:
    invalid = {
        "name": "PlanDraft",
        "input": {"plan": {"nodes": []}, "reasoning": "empty"},
    }
    builder = QueryPlanBuilderAgent(ReplyModel(invalid), max_iterations=2)
    for result in (
        builder.generate_plan("Build a workflow"),
        builder.refine_plan({"nodes": []}, "Add a start node", "review"),
    ):
        assert result["success"] is False
        assert result["plan"] is None
        assert result["error"]


def test_model_can_correct_an_invalid_graph() -> None:
    node = {
        "task_id": "start",
        "query_str": "Start",
        "definition": {"method": "START_END"},
    }
    valid = {"nodes": [node]}
    model = ReplyModel(
        {
            "name": "PlanDraft",
            "input": {"plan": {"nodes": [node, node]}, "reasoning": "two nodes"},
        },
        {"name": "PlanDraft", "input": {"plan": valid, "reasoning": "one unique node"}},
    )
    result = QueryPlanBuilderAgent(model).generate_plan("Create a start node")
    assert result["success"], result["error"]
    assert result["plan"] == valid
    assert len(model.requests) == 2


@pytest.mark.parametrize(
    ("method", "dependencies", "error"),
    [
        ("START_END", ["missing"], "unknown dependency"),
        ("START_END", ["start"], "cycle"),
        ("EXECUTOR_ENDPOINT", [], "START_END node"),
    ],
)
def test_plan_tool_and_structured_output_enforce_the_same_graph_rules(
    method: str, dependencies: list[str], error: str
) -> None:
    plan = {
        "nodes": [
            {
                "task_id": "start",
                "query_str": "Begin",
                "definition": {"method": method},
                "dependencies": dependencies,
            }
        ]
    }
    assert error in validate_query_plan(json.dumps(plan))
    with pytest.raises(ValidationError, match=error):
        PlanDraft.model_validate({"plan": plan, "reasoning": "Begin"})


def _plan_node(
    task_id: str,
    method: str,
    *parents: str,
    node_type: str = "COMPUTE",
    **definition: object,
) -> dict:
    return {
        "task_id": task_id,
        "query_str": task_id,
        "node_type": node_type,
        "dependencies": list(parents),
        "definition": {"method": method, **definition},
    }


def _assert_invalid_plan(nodes: list[dict], error: str) -> None:
    plan = {"nodes": nodes}
    assert error in validate_query_plan(json.dumps(plan))
    with pytest.raises(ValidationError, match=error):
        PlanDraft.model_validate({"plan": plan, "reasoning": "Check graph"})


@pytest.mark.parametrize(
    ("nodes", "error"),
    [
        (
            [
                _plan_node("start", "START_END"),
                _plan_node("side", "PROMPT"),
                _plan_node("end", "START_END", "side", "start"),
            ],
            "Root node 'side'",
        ),
        (
            [
                _plan_node("start", "START_END"),
                _plan_node("side", "PROMPT", "start"),
                _plan_node("end", "START_END", "start"),
            ],
            "Terminal node 'side'",
        ),
    ],
)
def test_all_graph_entry_and_exit_nodes_are_marked(
    nodes: list[dict], error: str
) -> None:
    _assert_invalid_plan(nodes, error)


@pytest.mark.parametrize(
    ("method", "node_type", "definition"),
    [
        (
            "BRANCH",
            "BRANCH",
            {"paths": [{"path_id": "else", "target_node_ids": ["missing"]}]},
        ),
        (
            "GUARDRAIL",
            "GUARDRAIL",
            {"guardrail_paths": [{"path_id": "fail", "target_node_ids": ["missing"]}]},
        ),
        (
            "GUARDRAIL",
            "GUARDRAIL",
            {"paths": [{"path_id": "fail", "target_node_ids": ["missing"]}]},
        ),
        ("SWITCH", "SWITCH", {"cases": {"invoice": ["end", "missing"]}}),
        ("SWITCH", "SWITCH", {"default_case": ["missing"]}),
    ],
)
def test_routing_destinations_must_exist(
    method: str, node_type: str, definition: dict
) -> None:
    _assert_invalid_plan(
        [
            _plan_node("start", "START_END"),
            _plan_node("route", method, "start", node_type=node_type, **definition),
            _plan_node("end", "START_END", "route"),
        ],
        "unknown route target 'missing'",
    )


@pytest.mark.parametrize(
    ("method", "node_type", "error"),
    [
        ("BRANCH", "COMPUTE", "requires node_type BRANCH"),
        ("SWITCH", "BRANCH", "requires node_type SWITCH"),
        ("MERGER_ENHANCED", "COMPUTE", "requires node_type MERGER"),
        ("GUARDRAIL", "SWITCH", "requires node_type GUARDRAIL"),
        ("LLM", "GUARDRAIL", "requires node_type COMPUTE"),
        ("NOT_A_METHOD", "COMPUTE", "unknown method 'NOT_A_METHOD'"),
    ],
)
def test_node_method_must_match_type(method: str, node_type: str, error: str) -> None:
    _assert_invalid_plan(
        [
            _plan_node("start", "START_END"),
            _plan_node("work", method, "start", node_type=node_type),
            _plan_node("end", "START_END", "work"),
        ],
        error,
    )


def test_valid_routes_and_schema_methods_survive_an_unordered_plan() -> None:
    plan = {
        "nodes": [
            _plan_node("merge", "MERGE", "noop", node_type="MERGER"),
            _plan_node("noop", "NOOP", "switch", node_type="MERGER"),
            _plan_node("end", "START_END", "merge"),
            _plan_node(
                "switch",
                "SWITCH",
                "start",
                node_type="SWITCH",
                cases={"invoice": ["noop"]},
            ),
            _plan_node("start", "START_END"),
        ]
    }
    assert validate_query_plan(json.dumps(plan)) == "valid"
    draft = PlanDraft.model_validate({"plan": plan, "reasoning": "Keep valid routes"})
    assert draft.plan.model_dump(exclude_unset=True) == plan
