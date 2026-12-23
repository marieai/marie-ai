"""Check the package protocol for Python-authored Strands agents."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from marie.agent import Agent, package_runner
from strands.multiagent import Swarm
from strands.multiagent.base import MultiAgentResult, Status
from strands.multiagent.graph import Graph


@pytest.mark.parametrize(
    "request_data",
    [
        {"task": " "},
        {"model": "other"},
        {"tools": [{"name": "tool"}]},
        {"selected_skill": "skill"},
        {"continuation": {}},
        {"session": "{}"},
    ],
)
def test_reject_before_import(
    monkeypatch: pytest.MonkeyPatch, request_data: dict
) -> None:
    request = {"task": "hello", **request_data}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    with pytest.raises(ValueError):
        package_runner.run_factory("never_import", model_id="saved")


@pytest.mark.parametrize("kind", [Agent, Graph, Swarm])
def test_factory_turn(
    kind: type, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    history = [{"role": "user", "content": [{"text": "previous"}]}]
    session = {
        "scope": "agent",
        "created_at": "2026-01-01T00:00:00Z",
        "schema_version": "1.0",
        "data": {"messages": history},
    }
    request = {
        "task": "hello",
        "system_message": "system",
        "session": json.dumps(session),
        "tools": [],
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request) + "\n{}\n"))
    monkeypatch.setenv("MODEL_URL", "http://example.invalid/v1")
    model = MagicMock()
    monkeypatch.setattr(package_runner, "openai_model", model)
    agent = MagicMock(spec=kind)
    factory = MagicMock(return_value=agent)
    monkeypatch.setitem(
        sys.modules, "example.agent", SimpleNamespace(build_agent=factory)
    )
    usage = {"inputTokens": 4, "outputTokens": 2, "totalTokens": 6, "other": 7}
    if kind is Agent:
        agent.system_prompt = "authored"
        agent.take_snapshot.return_value.to_dict.return_value = json.loads(
            request["session"]
        )
        agent.take_snapshot.return_value.to_dict.return_value["data"][
            "system_prompt"
        ] = "private"
        result = MagicMock(stop_reason="end_turn")
        result.metrics.accumulated_usage = usage
    else:
        result = MagicMock(
            spec=MultiAgentResult, status=Status.COMPLETED, accumulated_usage=usage
        )
    result.__str__.return_value = "reply\n"
    agent.return_value = result

    package_runner.run_factory("example", model_id="saved")

    model.assert_called_once_with(
        "saved", base_url="http://example.invalid/v1", stream=False
    )
    factory.assert_called_once_with(model=model.return_value, tools=[])
    if kind is Agent:
        agent.load_snapshot.assert_called_once()
        assert agent.system_prompt == "system\nauthored"
        assert agent.call_args.args == ("hello",)
    else:
        assert agent.call_args.args == ("system\n" + json.dumps(history) + "\nhello",)
    counters, reply = map(json.loads, capsys.readouterr().out.splitlines())
    assert counters == {
        "usage": {"inputTokens": 4, "outputTokens": 2, "totalTokens": 6}
    }
    assert json.loads(reply["result"])["data"] == {
        "messages": [
            {"role": "user", "content": [{"text": "hello"}]},
            {"role": "assistant", "content": [{"text": "reply"}]},
        ]
    }


def test_local_factory_keeps_import_and_callback_output_off_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "local_package"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "agent.py").write_text(
        "print('imported')\n"
        "def build_agent(*, model, tools):\n"
        "    print('constructed')\n"
        "    return model\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MODEL_URL", "http://example.invalid/v1")
    agent = MagicMock(spec=Agent)
    agent.return_value.stop_reason = "end_turn"
    agent.return_value.__str__.return_value = "hello\n"
    monkeypatch.setattr(package_runner, "openai_model", MagicMock(return_value=agent))
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"task":"ask"}\n'))
    package_runner.run_factory("local_package", model_id="saved")
    output = capsys.readouterr()
    assert output.out == "hello"
    assert output.err == "imported\nconstructed\n"


@pytest.mark.parametrize(
    "change",
    ["unknown", "missing", "duplicate", "disabled", "approval", "handoff", "limit"],
)
def test_factory_rejects_invalid_grants_before_import(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    assignment = {
        "toolId": "saved",
        "enabled": change != "disabled",
        "requireApproval": change == "approval",
    }
    descriptor = {
        "toolId": "unexpected" if change == "unknown" else "saved",
        "name": "handoff_to_agent" if change == "handoff" else "file_read",
        "description": "Read a file",
        "inputSchema": {"type": "object"},
    }
    request = {"task": "hello", "session": "null", "tools": [descriptor]}
    if change != "limit":
        request["session_output_limit"] = 4096
    if change == "missing":
        request["tools"] = []
    if change == "duplicate":
        request["tools"].append(descriptor)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    with pytest.raises(ValueError):
        package_runner.run_factory(
            "never_import", model_id="saved", assignments=[assignment]
        )


@pytest.mark.parametrize("kind", [Graph, Swarm, Agent])
def test_factory_rejects_unsupported_or_dropped_tools(
    kind: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = {
        "task": "hello",
        "tools": [
            {
                "toolId": "saved",
                "name": "file_read",
                "description": "Read",
                "inputSchema": {},
            }
        ],
    }
    monkeypatch.setenv("MODEL_URL", "http://example.invalid/v1")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    monkeypatch.setattr(package_runner, "openai_model", MagicMock())
    agent = MagicMock(spec=kind)
    if kind is Agent:
        agent.tool_registry = SimpleNamespace(registry={})
    monkeypatch.setitem(
        sys.modules, "example.agent", SimpleNamespace(build_agent=lambda **kw: agent)
    )
    with pytest.raises(ValueError, match="single Strands Agent|assigned tools"):
        package_runner.run_factory(
            "example",
            model_id="saved",
            assignments=[{"toolId": "saved", "enabled": True}],
        )
    agent.assert_not_called()
