"""Verify tool policy outcomes through Strands' tool dispatch."""

from typing import Any

import pytest
from marie.agent.guardrails import (
    Guardrail,
    GuardrailAction,
    GuardrailChain,
    GuardrailResult,
    ToolGuardrails,
)
from strands import Agent, tool
from strands.models.openai import OpenAIModel


@pytest.mark.parametrize(
    ("action", "expected_status", "expected_text"),
    [
        (GuardrailAction.ALLOW, "success", "document-42"),
        (GuardrailAction.BLOCK, "error", "restricted document"),
        (GuardrailAction.ESCALATE, "error", "human approval"),
    ],
)
def test_sdk_tool_calls_respect_guardrails(
    action: GuardrailAction, expected_status: str, expected_text: str
) -> None:
    evaluated = []
    executed = []

    class Policy(Guardrail):
        name = "test-policy"
        phase = "tool_call"

        async def evaluate(
            self, content: str, context: dict[str, Any]
        ) -> GuardrailResult:
            evaluated.append((content, context))
            return GuardrailResult(action=action, message="restricted document")

    @tool
    def read_document(identifier: str) -> str:
        """Return the requested document."""
        executed.append(identifier)
        return identifier

    agent = Agent(
        model=OpenAIModel(model_id="local", client_args={"api_key": "test"}),
        tools=[read_document],
        hooks=[ToolGuardrails(GuardrailChain([Policy()]))],
        callback_handler=None,
    )
    result = agent.tool.read_document(identifier="document-42")
    assert result["status"] == expected_status
    assert expected_text in result["content"][0]["text"]
    assert evaluated == [
        ("read_document", {"phase": "tool_call", "tool_name": "read_document"})
    ]
    assert executed == (["document-42"] if action == GuardrailAction.ALLOW else [])
