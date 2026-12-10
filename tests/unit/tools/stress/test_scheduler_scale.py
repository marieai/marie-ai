import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

from tools.stress import scheduler_scale


def test_pytest_skip_with_zero_exit_cannot_pass_a_scale_case(
    tmp_path: Path, monkeypatch
) -> None:
    controller = Mock()
    controller.wait.return_value = 0
    spawn = Mock(return_value=controller)
    monkeypatch.setattr(scheduler_scale.subprocess, "Popen", spawn)
    monkeypatch.setattr(scheduler_scale, "stop_process_group", Mock())
    result = scheduler_scale.run_case(
        tmp_path / "case", tmp_path / "scenario.py", [tmp_path], 30, 8, "example"
    )
    assert result == {"passed": False, "exit_code": 0}
    assert spawn.call_args.args[0][:2] == [
        str(scheduler_scale.TOOL_DIR / "with_scheduler_test_services.sh"),
        sys.executable,
    ]
    assert spawn.call_args.kwargs["start_new_session"] is True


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


def fake_docker(tmp_path: Path) -> dict[str, str]:
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/bin/sh
printf '%s\\n' "$*" >> "$DOCKER_TEST_LOG"
case "$1 $2" in
    'port '*) echo '127.0.0.1:15432' ;;
    'ps -aq') echo 'owned-container' ;;
    'network ls') echo 'owned-network' ;;
esac
"""
    )
    docker.chmod(0o755)
    return {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "DOCKER_TEST_LOG": str(tmp_path / "docker.log"),
        "MARIE_SCHEDULER_SCALE_SERVICE_RECEIPT": str(tmp_path / "service-id"),
    }


def test_service_pair_is_fresh_for_each_case_and_sql_profiling_is_opt_in(
    tmp_path: Path,
) -> None:
    env = fake_docker(tmp_path)
    identities = set()
    for profile in ("0", "1"):
        log = tmp_path / "docker.log"
        log.write_text("")
        subprocess.run(
            [scheduler_scale.TOOL_DIR / "with_scheduler_test_services.sh", "true"],
            env={**env, "MARIE_SCHEDULER_SCALE_PROFILE_SQL": profile},
            check=True,
        )
        service_id = UUID((tmp_path / "service-id").read_text().strip()).hex
        identities.add(service_id)
        calls = log.read_text()
        assert (
            f"network create --label com.marieai.scheduler-test-run={service_id}"
            in calls
        )
        assert f"marie-scheduler-{service_id}-postgres" in calls
        assert f"marie-scheduler-{service_id}-etcd" in calls
        assert ("pg_stat_statements.track=all" in calls) == (profile == "1")
        assert ("shared_preload_libraries=pg_cron,pg_stat_statements" in calls) == (
            profile == "1"
        )
        assert "rm --force --volumes owned-container" in calls
        assert "network rm owned-network" in calls
    assert len(identities) == 2


def test_terminating_service_wrapper_stops_workers_and_cleans_its_resources(
    tmp_path: Path,
) -> None:
    env = fake_docker(tmp_path)
    storage = tmp_path / "storage"
    storage.mkdir()
    env["MARIE_SCHEDULER_TEST_ETCD_STORAGE_DIR"] = str(storage)
    worker = tmp_path / "worker.py"
    worker.write_text(
        """import signal
from pathlib import Path

def stop(*_):
    Path('stopped').touch()
    raise SystemExit()

signal.signal(signal.SIGTERM, stop)
signal.alarm(15)
Path('ready').touch()
signal.pause()
"""
    )
    with subprocess.Popen(
        [
            scheduler_scale.TOOL_DIR / "with_scheduler_test_services.sh",
            "bash",
            "-c",
            'trap "wait; exit" TERM; "$@" & wait',
            "sh",
            sys.executable,
            str(worker),
        ],
        cwd=tmp_path,
        env=env,
    ) as process:
        try:
            deadline = time.monotonic() + 5
            while not (tmp_path / "ready").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert (tmp_path / "ready").is_file()
            assert len(list(storage.iterdir())) == 1
        finally:
            process.terminate()
            assert process.wait(timeout=15) == 143
    assert (tmp_path / "stopped").is_file()
    calls = (tmp_path / "docker.log").read_text()
    assert "rm --force --volumes owned-container" in calls
    assert "network rm owned-network" in calls
    assert not list(storage.iterdir())


def test_etcd_bind_mount_cleans_only_the_owned_directory(tmp_path: Path) -> None:
    storage = tmp_path / "storage with spaces"
    storage.mkdir()
    sentinel = storage / "keep"
    sentinel.touch()
    env = {
        **fake_docker(tmp_path),
        "MARIE_SCHEDULER_TEST_ETCD_STORAGE_DIR": str(storage),
    }
    for status in (0, 2):
        probe = """
import os, sys
from pathlib import Path
owned, = Path(os.environ['MARIE_SCHEDULER_TEST_ETCD_STORAGE_DIR']).glob('marie-etcd-*')
assert owned.stat().st_mode & 0o777 == 0o700
(owned / 'member').mkdir()
(owned / 'member' / 'data').touch()
sys.exit(int(sys.argv[1]))
"""
        result = subprocess.run(
            [
                scheduler_scale.TOOL_DIR / "with_scheduler_test_services.sh",
                sys.executable,
                "-c",
                probe,
                str(status),
            ],
            env=env,
        )
        assert result.returncode == status
        assert list(storage.iterdir()) == [sentinel]
    calls = (tmp_path / "docker.log").read_text()
    assert f"--user {os.getuid()}:{os.getgid()}" in calls
    assert "--unsafe-no-fsync" not in calls


def test_scale_plugin_records_only_counter_deltas(tmp_path: Path, monkeypatch) -> None:
    class Response(list):
        status = 200

    def snapshot(count: int) -> Response:
        return Response(
            [
                f'etcd_server_range_duration_seconds_count{{success="true"}} {count}\n'.encode(),
                f'etcd_server_apply_duration_seconds_sum{{op="Txn",success="true",version="v3"}} {count / 2}\n'.encode(),
                b'etcd_server_apply_duration_seconds_count{op="Alarm",success="true"} 100\n',
                f'etcd_disk_wal_fsync_duration_seconds_count {count * 2}\n'.encode(),
                b'etcd_unrelated_private_label{detail="hidden"} 100\n',
            ]
        )

    connection = Mock()
    connection.getresponse.side_effect = [snapshot(2), snapshot(5)]
    monkeypatch.setattr(
        scheduler_scale.http.client, "HTTPConnection", Mock(return_value=connection)
    )
    destination = tmp_path / "metrics.json"
    monkeypatch.setenv("MARIE_SCHEDULER_SCALE_ETCD_METRICS", str(destination))
    monkeypatch.setenv("MARIE_SUSPENSION_HA_ETCD_PORT", "13079")
    session = SimpleNamespace()
    scheduler_scale.pytest_sessionstart(session)
    scheduler_scale.pytest_sessionfinish(session, 0)
    assert json.loads(destination.read_text()) == {
        "range_count": 3,
        "range_seconds": 0,
        "txn_apply_count": 0,
        "txn_apply_seconds": 1.5,
        "slow_apply_count": 0,
        "wal_fsync_count": 6,
        "wal_fsync_seconds": 0,
    }
