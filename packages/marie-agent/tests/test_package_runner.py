"""Exercise the single-turn protocol with local, deterministic model responses."""

import io
import json
import sys
from unittest.mock import MagicMock

import pytest
from marie.agent.package_runner import run_agent

from marie.agent import AgentDefinition, ModelConfig


@pytest.fixture
def definition() -> AgentDefinition:
    return AgentDefinition(
        name="Review",
        model=ModelConfig("saved"),
        instructions=("Classify.",),
        output_schema={"type": "object", "required": ["count"]},
    )


@pytest.mark.parametrize(
    ("request_data", "error"),
    [
        ({"model": "different"}, "Requested model differs"),
        ({"task": "  "}, "nonempty task"),
        ({"endpoint": "other"}, "single text task"),
    ],
)
def test_request_validation(
    definition: AgentDefinition,
    monkeypatch: pytest.MonkeyPatch,
    request_data: dict[str, str],
    error: str,
) -> None:
    request = {"task": "Count", "system_message": "System", **request_data}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    with pytest.raises(ValueError, match=error):
        run_agent(definition)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ('{"count": 2}', None),
        ('{"count": 1, "count": 2}', "Duplicate field"),
        ('{"count": 1e999}', "Out of range"),
        ('{"missing": 2}', "does not match"),
    ],
)
def test_validate_output_before_writing(
    definition: AgentDefinition,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    text: str,
    error: str | None,
) -> None:
    request = {"task": "Count", "system_message": "System"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    factory = MagicMock()
    monkeypatch.setattr(AgentDefinition, "build", factory)
    result = factory.return_value.__enter__.return_value.return_value
    result.stop_reason = "end_turn"
    result.__str__.return_value = text + "\n"
    if error:
        with pytest.raises(ValueError, match=error):
            run_agent(definition)
        assert capsys.readouterr().out == ""
    else:
        run_agent(definition)
        assert capsys.readouterr().out == text
