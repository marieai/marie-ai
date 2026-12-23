"""Check SDK dispatch before running any developer code."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from marie.agent import AgentDefinition, ModelConfig, package_runner
from marie.agent.runtime.__main__ import main

MODULE = "studio_agent_" + "a" * 64
MANIFEST = {
    "schemaVersion": 2,
    "moduleName": MODULE,
    "entryPoint": MODULE,
    "modelId": "saved-alias",
    "factory": MODULE + ".agent:build_agent",
}


def test_runtime_uses_saved_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("manifest.json").write_text(json.dumps(MANIFEST))
    monkeypatch.setattr(sys, "argv", ["runtime", "--entrypoint", "agent:build_agent"])
    run = Mock()
    monkeypatch.setattr(package_runner, "run_factory", run)
    main()
    run.assert_called_once_with(
        MODULE,
        model_id="saved-alias",
        assignments=[],
        allow_step_tools=False,
        review_all=False,
    )


@pytest.mark.parametrize(
    ("changes", "entrypoint"),
    [
        ({"schemaVersion": 1}, None),
        ({"factory": MODULE + ".other:execute"}, None),
        ({"factory": MODULE + ".agent:other"}, None),
        ({"moduleName": "other"}, None),
        ({"entryPoint": "other"}, None),
        ({"modelId": ""}, None),
        ({"composition": {"kind": "graph"}}, None),
        ({}, "other:build_agent"),
        ({}, "agent:definition"),
    ],
)
def test_reject_before_import(
    changes: dict, entrypoint: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = Mock()
    monkeypatch.setattr(package_runner, "import_module", loader)
    with pytest.raises(ValueError):
        package_runner.run_package({**MANIFEST, **changes}, entrypoint=entrypoint)
    loader.assert_not_called()


def test_visual_definition_requires_saved_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    definition = AgentDefinition(
        name="Example",
        model=ModelConfig(model_id="saved-alias"),
        instructions=("Test",),
    )
    loader = Mock(return_value=SimpleNamespace(definition=definition))
    run = Mock()
    monkeypatch.setattr(package_runner, "import_module", loader)
    monkeypatch.setattr(package_runner, "run_agent", run)
    visual = {**MANIFEST, "factory": MODULE + ".agent:definition"}
    package_runner.run_package(visual)
    loader.assert_called_once_with(".agent", MODULE)
    with pytest.raises(ValueError, match="mismatched model"):
        package_runner.run_package({**visual, "modelId": "other"})
    run.assert_called_once_with(definition)
