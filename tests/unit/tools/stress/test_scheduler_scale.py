from pathlib import Path
from unittest.mock import Mock

from tools.stress import scheduler_scale


def test_pytest_skip_with_zero_exit_cannot_pass_a_scale_case(
    tmp_path: Path, monkeypatch
) -> None:
    controller = Mock()
    controller.wait.return_value = 0
    monkeypatch.setattr(
        scheduler_scale.subprocess, "Popen", Mock(return_value=controller)
    )
    monkeypatch.setattr(scheduler_scale, "stop_process_group", Mock())
    result = scheduler_scale.run_case(
        tmp_path / "case", tmp_path / "scenario.py", [tmp_path], 30, 8, "example"
    )
    assert result == {"passed": False, "exit_code": 0}


def test_failure_report_keeps_only_progress_and_counts(tmp_path: Path) -> None:
    log = tmp_path / "pytest.log"
    log.write_text(
        'HA phase restarted_process_dispatched, submitted=17, tickets=1\n'
        'HA FAILURE {"jobs":[["created",9]],"dispatch":[["gateway-0",7]],'
        '"errors":[["gateway-0","private runtime detail"]],"logs":"private path"}\n'
    )
    assert scheduler_scale.failure_details(log) == {
        "last_checkpoint": "restarted_process_dispatched",
        "job_states": {"created": 9},
        "dispatches": {"gateway-0": 7},
        "worker_errors": 1,
    }
