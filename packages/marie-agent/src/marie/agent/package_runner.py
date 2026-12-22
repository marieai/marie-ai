"""Execute one agent task using the Marie Sandbox stdin/stdout protocol."""

import json
import sys

from marie.agent.definition import AgentDefinition


def run_agent(definition: AgentDefinition) -> None:
    """Execute one saved agent using the Marie Sandbox stdin/stdout protocol."""
    model_id = definition.model.model_id
    request = json.loads(sys.stdin.readline())
    if not isinstance(request, dict) or request.keys() - {
        "task",
        "system_message",
        "model",
        "session",
        "tools",
        "session_output_limit",
        "continuation",
        "selected_skill",
    }:
        raise ValueError("Expected a single text task")
    task = request.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("A nonempty task is required")
    if request.get("model", model_id) != model_id:
        raise ValueError("Requested model differs from the saved model")
    session = None
    if "session" in request:
        from marie.agent.turn_session import TurnSession

        session = TurnSession(request["session"])
    observer = None
    if "tools" in request:
        from marie.agent.repository_tools import (
            RepositoryHooks,
            report_turn,
        )

        observer = RepositoryHooks(request["tools"])
    with definition.build(
        request.get("system_message"),
        tools=request.get("tools"),
        observer=observer,
        session=session,
        selected_skill=request.get("selected_skill"),
    ) as agent:
        if "continuation" in request:
            from marie.agent.repository_tools import resume_agent

            result = resume_agent(agent, request["continuation"])
        else:
            result = agent(task)
        if observer is not None:
            report_turn(observer, agent, result)
            if result.stop_reason == "interrupt":
                return
        if result.stop_reason != "end_turn":
            raise RuntimeError("Agent did not complete its turn")
        text = str(result).removesuffix("\n")
        if not text.strip():
            raise ValueError("Agent returned empty text")
        if definition.output_schema is not None:
            from jsonschema import Draft202012Validator

            def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
                obj = dict(pairs)
                if len(obj) != len(pairs):
                    raise ValueError("Duplicate field in agent output")
                return obj

            document = json.loads(text, object_pairs_hook=unique_keys)
            # Reject non-finite numbers, including exponents that overflow on parsing.
            json.dumps(document, allow_nan=False)
            if not Draft202012Validator(definition.output_schema).is_valid(document):
                raise ValueError("Agent output does not match the saved schema")
        if session is not None:
            snapshot = session.completed(task)
            if request.get("tools"):
                from marie.agent.repository_tools import session_tool_snapshot

                text = session_tool_snapshot(snapshot, request["session_output_limit"])
            else:
                text = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
        if observer is not None:
            text = (
                json.dumps({"result": text}, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
        sys.stdout.write(text)
