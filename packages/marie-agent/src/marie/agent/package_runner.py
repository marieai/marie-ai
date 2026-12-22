"""Execute one agent task using the Marie Sandbox stdin/stdout protocol."""

from __future__ import annotations

import json
import os
import re
import sys
from contextlib import redirect_stdout
from importlib import import_module
from typing import Any

from marie.agent.definition import AgentDefinition
from marie.agent.runtime import openai_model


def _read_request(model_id: str) -> dict[str, Any]:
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
    return request


def _write_result(text: str, *, framed: bool) -> None:
    if framed:
        text = (
            json.dumps({"result": text}, ensure_ascii=False, separators=(",", ":"))
            + "\n"
        )
    sys.stdout.write(text)


def run_package(manifest: dict[str, Any], *, entrypoint: str | None = None) -> None:
    """Dispatch the verified package export without loading a project launcher."""
    if not isinstance(manifest, dict) or manifest.get("schemaVersion") != 2:
        raise ValueError("Expected a Studio SDK runtime package")
    module = manifest.get("moduleName")
    model_id = manifest.get("modelId")
    if (
        not isinstance(module, str)
        or not re.fullmatch(r"studio_agent_[a-f0-9]{64}", module)
        or manifest.get("entryPoint") != module
        or not isinstance(model_id, str)
        or not model_id.strip()
    ):
        raise ValueError("Invalid package module or model")
    if "composition" in manifest:
        raise ValueError("Use the Marie member scheduler for a Studio composition")
    factory = manifest.get("factory")
    if factory not in (f"{module}.agent:build_agent", f"{module}.agent:definition"):
        raise ValueError("Unsupported package factory")
    if entrypoint is not None and entrypoint not in (
        factory,
        factory[len(module) + 1 :],
    ):
        raise ValueError("Entry point differs from the saved package")
    if factory == f"{module}.agent:build_agent":
        run_factory(module, model_id=model_id)
        return
    with redirect_stdout(sys.stderr):
        definition = import_module(".agent", module).definition
    if (
        not isinstance(definition, AgentDefinition)
        or definition.model.model_id != model_id
    ):
        raise ValueError("Invalid agent definition or mismatched model")
    run_agent(definition)


def run_agent(definition: AgentDefinition) -> None:
    """Execute one saved agent using the Marie Sandbox stdin/stdout protocol."""
    request = _read_request(definition.model.model_id)
    task = request["task"]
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
        _write_result(text, framed=observer is not None)


def run_factory(package: str, *, model_id: str) -> None:
    """Run the package's build_agent factory for one AgentExecutor or local task."""
    from marie.agent.turn_session import session_state
    from strands import Agent
    from strands.multiagent import Swarm
    from strands.multiagent.base import MultiAgentResult, Status
    from strands.multiagent.graph import Graph
    from strands.types import Snapshot

    request = _read_request(model_id)
    if (
        request.get("tools")
        or request.get("selected_skill")
        or "continuation" in request
    ):
        raise ValueError(
            "This package has no assigned tools, skills or pending approvals"
        )
    task = request["task"]
    instructions = request.get("system_message") or ""
    previous = json.loads(request["session"]) if "session" in request else None
    history = []
    if previous is not None:
        session_state(previous)
        history = previous["data"]["messages"]

    # User modules can print even during import. stdout belongs to the executor.
    with redirect_stdout(sys.stderr):
        build_agent = import_module(".agent", package).build_agent
        model = openai_model(model_id, base_url=os.environ["MODEL_URL"], stream=False)
        agent = build_agent(model=model, tools=[])
        if isinstance(agent, Agent):
            if history:
                agent.load_snapshot(Snapshot.from_dict(previous))
            if instructions:
                agent.system_prompt = instructions + "\n" + (agent.system_prompt or "")
            result = agent(task)
        elif isinstance(agent, (Graph, Swarm)):
            context = json.dumps(history, ensure_ascii=False) if history else ""
            result = agent("\n".join(filter(None, [instructions, context, task])))
        else:
            raise TypeError("build_agent must return an Agent, Graph or Swarm")

        if isinstance(result, MultiAgentResult):
            if result.status != Status.COMPLETED:
                raise RuntimeError("Composition did not finish")
            usage = result.accumulated_usage
        else:
            if result.stop_reason != "end_turn":
                raise RuntimeError("Agent did not finish")
            usage = result.metrics.accumulated_usage
        text = str(result).removesuffix("\n")
        if not text.strip():
            raise ValueError("Agent returned empty text")
        if "session" in request:
            if isinstance(agent, Agent):
                completed = agent.take_snapshot(preset="session").to_dict()
                completed["data"].pop("system_prompt", None)
            else:
                completed = {"scope": "agent", "schema_version": "1.0", "data": {}}
            # The host owns bounded history. Return just this turn.
            completed["data"]["messages"] = [
                {"role": "user", "content": [{"text": task}]},
                {"role": "assistant", "content": [{"text": text}]},
            ]
            text = json.dumps(completed, ensure_ascii=False, separators=(",", ":"))

    if "tools" in request:
        from marie.agent.repository_tools import report_usage

        report_usage(usage)
    _write_result(text, framed="tools" in request)
