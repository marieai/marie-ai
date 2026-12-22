import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from marie.agent_package_cli import main

MODULE = "studio_agent_" + "a" * 64


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["agent"])
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:4000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-by-test")
    monkeypatch.delenv("MODEL_URL", raising=False)
    Path("manifest.json").write_text(json.dumps({"entryPoint": MODULE}))
    run = Mock(return_value=Mock(returncode=7))
    monkeypatch.setattr("subprocess.run", run)
    return run


def test_piped_task_and_child_exit_code(
    package: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("first\nsecond"))
    assert main() == 7
    command = package.call_args
    assert command.args == ([sys.executable, "-m", MODULE],)
    assert command.kwargs["env"]["MODEL_URL"] == "http://localhost:4000/v1"
    assert json.loads(command.kwargs["input"])["task"] == "first\nsecond"


def test_sdk_runtime(package: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    Path("manifest.json").write_text(
        json.dumps({"entryPoint": MODULE, "schemaVersion": 2})
    )
    monkeypatch.setattr(sys, "argv", ["agent", "Check orders"])
    assert main() == 7
    assert package.call_args.args == ([sys.executable, "-m", "marie.agent.runtime"],)


def test_prompt(package: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["agent", "--system-message", "Be brief."])
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True, readline=lambda: "Hi"))
    main()
    assert json.loads(package.call_args.kwargs["input"]) == {
        "task": "Hi",
        "system_message": "Be brief.",
    }


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": [{"enabled": True}]},
        {"members": [{"name": "Reviewer"}]},
        {"composition": {"kind": "graph"}},
        {"entryPoint": "other_module"},
        {"schemaVersion": 3},
    ],
)
def test_rejects_unsupported_exports(package: Mock, extra: dict) -> None:
    Path("manifest.json").write_text(json.dumps({"entryPoint": MODULE, **extra}))
    with pytest.raises(SystemExit, match="2"):
        main()
    package.assert_not_called()


def test_missing_credentials(
    package: Mock, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "OPENAI_API_KEY" in capsys.readouterr().err
    package.assert_not_called()
