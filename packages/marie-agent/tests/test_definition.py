"""Check the Studio factory at the SDK boundary without contacting a model."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from marie.agent.repository_tools import RepositoryHooks
from strands.models import Model
from strands.tools.executors.sequential import SequentialToolExecutor

from marie.agent import AgentDefinition, AgentFactory, ModelConfig


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Mock:
    model = Mock(spec=Model)
    model.get_config.return_value = {"model_id": "fixture"}
    create = Mock(return_value=model)
    monkeypatch.setattr("marie.agent.definition.openai_model", create)
    monkeypatch.setenv("MODEL_URL", "http://fixture.invalid/v1")
    return create


def definition(**changes: object) -> AgentDefinition:
    return AgentDefinition(
        name="Reviewer",
        model=ModelConfig(
            "fixture", temperature=0, reasoning_effort="low", verbosity="high"
        ),
        instructions=("Role", "Goal"),
        **changes,
    )


def test_model_and_instructions(provider: Mock) -> None:
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    saved = definition(output_schema=schema, schema_name="Review")
    messages = [{"role": "user", "content": [{"text": "Test"}]}]
    with saved.build("System", messages) as agent:
        assert agent.name == "Reviewer"
        assert agent.system_prompt == "System\n\nRole\n\nGoal"
        assert agent.messages == messages
    provider.assert_called_once_with(
        "fixture",
        base_url="http://fixture.invalid/v1",
        stream=False,
        params={
            "temperature": 0,
            "reasoning_effort": "low",
            "verbosity": "high",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "Review", "strict": True, "schema": schema},
            },
        },
    )


def test_runtime_checks_before_model_creation(provider: Mock) -> None:
    with pytest.raises(ValueError, match="Runtime system"):
        definition().build(" ")
    with pytest.raises(ValueError, match="Skill is not assigned"):
        definition().build("System", selected_skill="missing")
    with pytest.raises(RuntimeError, match="cannot execute agent members"):
        definition(members=[{}]).build("System")
    with pytest.raises(ValueError, match="Tool grant"):
        definition(tool_assignments=[{"toolId": "t", "enabled": True}]).build("System")
    with pytest.raises(ValueError, match="Tool grant"):
        definition().build("System", tools=[{"toolId": "t", "name": "test"}])
    provider.assert_not_called()


def test_skills_are_per_build(provider: Mock) -> None:
    saved = definition(
        skills=[
            {"name": "review", "description": "Review", "instructions": "Check dates."}
        ]
    )
    with saved.build("System", selected_skill="review") as agent:
        assert (
            agent.system_prompt
            == "System\n\nActive skill: review\nCheck dates.\n\nRole\n\nGoal"
        )
    with saved.build("System") as agent:
        assert "Check dates." not in agent.system_prompt
        assert (
            "Check dates."
            in agent.tool.skills(skill_name="review")["content"][0]["text"]
        )
    with pytest.raises(ValueError, match="Skill is not assigned"):
        saved.build("System", selected_skill="other")


def test_hooks_members_and_session(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Observer(RepositoryHooks):
        def __bool__(self) -> bool:
            return False

    observer = Observer([])
    saved = definition(
        members=[{"id": "a-b", "name": "Reader", "description": "Read."}]
    )
    construct = Mock()
    monkeypatch.setattr("marie.agent.definition.Agent", construct)
    session = SimpleNamespace(options=lambda: {"session_manager": "saved"})
    AgentFactory.build(saved, "System", None, [], observer, session=session)
    options = construct.call_args.kwargs
    assert options["hooks"] == [observer]
    assert options["session_manager"] == "saved"
    assert isinstance(options["tool_executor"], SequentialToolExecutor)
    assert options["tools"] == [observer.delegates["ask_ab"]]
    conflict = SimpleNamespace(options=lambda: {"hooks": []})
    with pytest.raises(ValueError, match="hooks"):
        saved.build("System", observer=observer, session=conflict)


def test_board_tools_are_scoped_to_the_invocation(provider: Mock) -> None:
    from uuid import NAMESPACE_URL, uuid5

    saved = definition()
    tools = [
        {
            "toolId": str(uuid5(NAMESPACE_URL, "marie:board:" + name)),
            "name": name,
            "description": "Shared case tool.",
            "inputSchema": {"type": "object", "properties": {}},
        }
        for name in ("board_read", "board_publish", "board_note")
    ]
    with saved.build("System", tools=tools) as agent:
        assert set(agent.tool_registry.registry) == {t["name"] for t in tools}
    with saved.build("System") as agent:
        assert not agent.tool_registry.registry
    with pytest.raises(ValueError, match="Tool grant"):
        saved.build("System", tools=[{**tools[0], "toolId": tools[1]["toolId"]}])
