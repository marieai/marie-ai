"""Exercise invoice approvals across separate command-line processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3] / "examples/agents/resume_agent_approval.py"
)
SESSION = "invoice-1042"
pytestmark = pytest.mark.skipif(
    os.name != "posix" or not os.getenv("MARIE_AGENT_AIMOCK_URL"),
    reason="Requires local POSIX file locks and the agent AIMock fixture",
)


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    return [
        sys.executable,
        str(SCRIPT),
        "--aimock-url",
        os.environ["MARIE_AGENT_AIMOCK_URL"],
        "--session-dir",
        str(tmp_path),
    ]


def run(cli: list[str], *args: str, code: int = 0) -> str:
    result = subprocess.run([*cli, *args], capture_output=True, text=True, timeout=40)
    assert result.returncode == code, (result.stdout, result.stderr)
    return result.stderr if code else result.stdout


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_persisted_invoice_review(
    tmp_path: Path, cli: list[str], decision: str
) -> None:
    receipt = tmp_path / "reviews" / f"{SESSION}.json"
    pending = run(cli, "start", SESSION)
    assert (
        "Pending" in pending and "INV-1042" in pending and "Total verified" in pending
    )
    assert not receipt.exists()

    outcome = run(cli, "resume", SESSION, decision)
    if decision == "approve":
        assert "Recorded" in outcome
        assert json.loads(receipt.read_text()) == {
            "invoice_id": "INV-1042",
            "note": "Total verified",
        }
        receipt_time = receipt.stat().st_mtime_ns
    else:
        assert "CONFIRMATION_FAILED" in outcome
        assert not receipt.exists()

    assert "No pending approval" in run(cli, "resume", SESSION, decision)
    other_decision = "deny" if decision == "approve" else "approve"
    assert "Decision already recorded" in run(
        cli, "resume", SESSION, other_decision, code=2
    )
    if decision == "approve":
        assert receipt.stat().st_mtime_ns == receipt_time
    else:
        assert not receipt.exists()


def test_crash_after_receipt_preserves_approval(tmp_path: Path, cli: list[str]) -> None:
    run(cli, "start", SESSION)
    exit_after_publish = """
import os
import runpy
import sys
replace = os.replace
def replace_and_exit(source, target, *args, **kwargs):
    replace(source, target, *args, **kwargs)
    if os.path.basename(target) == "invoice-1042.json":
        os._exit(91)
os.replace = replace_and_exit
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    run(
        [cli[0], "-c", exit_after_publish, *cli[1:]],
        "resume",
        SESSION,
        "approve",
        code=91,
    )
    receipt = tmp_path / "reviews" / f"{SESSION}.json"
    receipt_time = receipt.stat().st_mtime_ns
    assert "Decision already recorded" in run(cli, "resume", SESSION, "deny", code=2)
    assert "Already recorded" in run(cli, "resume", SESSION, "approve")
    assert receipt.stat().st_mtime_ns == receipt_time
    assert "No pending approval" in run(cli, "resume", SESSION, "approve")


def test_concurrent_conflicting_decisions(tmp_path: Path, cli: list[str]) -> None:
    run(cli, "start", SESSION)
    reviewers = {
        decision: subprocess.Popen(
            [*cli, "resume", SESSION, decision],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for decision in ["approve", "deny"]
    }
    for reviewer in reviewers.values():
        _, error = reviewer.communicate(timeout=40)
        if reviewer.returncode:
            assert "Decision already recorded" in error
    assert sorted(reviewer.returncode for reviewer in reviewers.values()) == [0, 2]
    assert (tmp_path / "reviews" / f"{SESSION}.json").exists() == (
        reviewers["approve"].returncode == 0
    )
