import asyncio
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from tools.stress import scheduler_scale


def test_suite_uses_one_harness_snapshot_after_sources_change(tmp_path, monkeypatch):
    source, frozen = tmp_path / "source", tmp_path / "frozen"
    files = (*scheduler_scale.HARNESS_FILES, scheduler_scale.SINGLE_SCENARIO)
    for relative in files:
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(scheduler_scale.REPO / relative, target)
    (source / "unrelated.txt").write_text("outside the allowlist")
    scheduler_scale.git(source, "init", "--quiet")
    scheduler_scale.git(source, "add", "--", ".")
    tree = scheduler_scale.git(source, "write-tree")
    clean = scheduler_scale.snapshot_harness(source, tmp_path / "clean", tree, "suspension")
    assert clean["harness_matches_revision"] and not clean["harness_revision_mismatches"]
    assert str(scheduler_scale.SINGLE_SCENARIO) not in clean["harness_sha256"]
    helper = Path("tests/events/runtime_identity.py")
    with (source / helper).open("a") as current:
        current.write("\n# local harness change\n")
    receipt = scheduler_scale.snapshot_harness(source, frozen, tree, "single")
    assert receipt["harness_matches_revision"] is False
    assert receipt["harness_revision_mismatches"] == [str(helper)]
    assert set(receipt["harness_sha256"]) == {str(f) for f in files}
    assert not (frozen / "unrelated.txt").exists()

    # Simulate a checkout change between arms, including the plugin and its worker.
    for relative in files:
        (source / relative).write_text("changed after capture")
        digest = hashlib.sha256((frozen / relative).read_bytes()).hexdigest()
        assert digest == receipt["harness_sha256"][str(relative)]

    driver = runpy.run_path(str(frozen / "tools/stress/scheduler_scale.py"))
    proc = Mock()
    proc.wait.return_value = 1
    spawn = Mock(return_value=proc)
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", spawn)
        patch.setitem(driver["run_case"].__globals__, "stop_process_group", Mock())
        driver["run_case"](
            tmp_path / "case", frozen / scheduler_scale.SINGLE_SCENARIO, [source],
            4, 2, "snapshot", job_shape="single",
        )
    command = spawn.call_args.args[0]
    env = spawn.call_args.kwargs["env"]
    assert command[0] == str(frozen / "tools/stress/with_scheduler_test_services.sh")
    assert command[command.index("-c") + 1] == str(frozen / "pytest.ini")
    assert command[-1] == str(frozen / scheduler_scale.SINGLE_SCENARIO)
    assert env["MARIE_PSQL_DIR"] == str(source / "config/psql")

    modules = {
        "scheduler_scale": "tools/stress/scheduler_scale.py",
        "scheduler_scale_submit": "tools/stress/scheduler_scale_submit.py",
        "gateway_e2e_stresser": "tools/stress/gateway_e2e_stresser.py",
        "tools.stress.gateway_e2e_reporting": "tools/stress/gateway_e2e_reporting.py",
        "tests.events.runtime_identity": str(helper),
        "tests.integration.scheduler._queue_consumer_harness": str(
            scheduler_scale.SCENARIO.with_name("_queue_consumer_harness.py")
        ),
        "tests.integration.scheduler.test_gateway_suspension_ha": str(scheduler_scale.SCENARIO),
        "tests.integration.scheduler._gateway_suspension_ha_worker": str(scheduler_scale.WORKER_FIXTURE),
    }
    # Probe Python's actual module search order with the corrupted source as cwd.
    probe = (
        "import importlib.util, json, sys; "
        "print(json.dumps({m: importlib.util.find_spec(m).origin for m in sys.argv[1:]}))"
    )
    origins = subprocess.check_output(
        [command[1], command[2], "-c", probe, *modules], cwd=source, env=env, text=True
    )
    assert json.loads(origins) == {m: str(frozen / p) for m, p in modules.items()}


def test_failure_receipt_keeps_only_submission_index_type_and_progress(tmp_path):
    log = tmp_path / "pytest.log"
    log.write_text(
        "Capacity completions 1000/50000\n"
        "RuntimeError: Fixture submission 14832 failed (HTTP_503) private details\n"
        "RuntimeError: Fixture submission 14835 failed (HTTP_403)\n"
    )
    assert scheduler_scale.failure_details(log) == {
        "last_completed": 1000,
        "first_submission_error": {"index": 14832, "type": "HTTP_503"},
    }


async def test_submit_timeout_distinguishes_pool_wait_from_awaiting_response(
    monkeypatch, tmp_path
):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    monkeypatch.syspath_prepend(str(scheduler_scale.TOOL_DIR))
    import scheduler_scale_submit as sender

    accepted = []
    first_seen = asyncio.Event()
    release = {0: asyncio.Event(), 2: asyncio.Event()}

    async def accept(request):
        body = await request.json()
        action = body["parameters"]["invoke_action"]
        index = int(action["metadata"]["ref_id"])
        accepted.append(index)
        first_seen.set()
        if index in release:
            await release[index].wait()
        return web.json_response({"parameters": {"status": "ok", "job_id": str(index)}})

    app = web.Application()
    app.router.add_post("/api/v1/invoke", accept)
    async with (
        TestServer(app, host="127.0.0.1") as server,
        sender.stress_submitter(in_flight=1) as submit,
    ):
        monkeypatch.setattr(sender, "_SUBMIT_TIMEOUT_SECONDS", 3)
        blocker = asyncio.create_task(submit(server.port, "fixture-0", 0, "run"))
        try:
            await asyncio.wait_for(first_seen.wait(), timeout=2)
            monkeypatch.setattr(sender, "_SUBMIT_TIMEOUT_SECONDS", 0.12)
            for index, phase in [(1, "pool_wait"), (2, "awaiting_response")]:
                with pytest.raises(RuntimeError) as failure:
                    await submit(server.port, "fixture-probe", index, "run")
                assert "fixture-probe" not in str(failure.value)
                log = tmp_path / "failure.log"
                log.write_text(str(failure.value))
                result = scheduler_scale.failure_details(log)["first_submission_error"]
                assert (result["index"], result["type"], result["phase"]) == (
                    index,
                    "TIMEOUT",
                    phase,
                )
                assert result["elapsed_ms"] >= 80 and result["phase_ms"] >= 80
                if index == 1:
                    assert result["pool_ms"] >= 80
                    assert accepted == [0]
                    release[0].set()
                    assert await blocker == "0"
                else:
                    assert result["pool_ms"] == 0
                    assert accepted == [0, 2]
        finally:
            for gate in release.values():
                gate.set()
            await asyncio.gather(blocker, return_exceptions=True)


@pytest.mark.parametrize("shards", [1, 5])
async def test_http_submissions_use_the_gateways_subscribed_queue(
    shards: int, monkeypatch
) -> None:
    from tests.integration.scheduler.test_gateway_capacity_jobs import _gateway_queues

    monkeypatch.syspath_prepend(str(scheduler_scale.TOOL_DIR))
    import scheduler_scale_submit as sender

    ports = list(range(18000, 18010))
    queues = _gateway_queues(len(ports), shards)
    expected = ["ha"] * 10 if shards == 1 else [f"ha-{i}" for i in range(5)] * 2
    assert queues == expected

    async def capture(client, run, metadata):
        action = client._build_submit_request(run, metadata)["parameters"][
            "invoke_action"
        ]
        assert action["name"] == run.job_name == expected[run.job_index % len(ports)]
        assert action["metadata"]["planner"] == "ha-suspension"
        assert client._http_session.connector.limit == 128
        assert client.api_key == "mau_" + str(run.job_index % 2) * 54
        assert "api_key" not in action and "hitl_scope" not in action
        return SimpleNamespace(success=True, job_id=str(run.job_index))

    monkeypatch.setattr(sender._FixtureStresser, "_submit_http", capture)
    async with sender.stress_submitter(
        dict(zip(ports, queues)), in_flight=128
    ) as submit:
        for index in range(20):
            token = "mau_" + str(index % 2) * 54
            assert await submit(ports[index % 10], token, index, "run") == str(index)


@pytest.mark.parametrize(
    ("gateways", "shards", "mode"),
    [(10, 0, "single"), (10, 3, "single"), (10, 10, "single"), (10, 5, "suspension")],
)
def test_cli_rejects_invalid_queue_shards_before_provisioning(
    gateways: int, shards: int, mode: str, monkeypatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scheduler_scale",
            "--workload",
            "capacity",
            "--job-shape",
            mode,
            "--gateways",
            str(gateways),
            "--queue-shards",
            str(shards),
            "--output-dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as exit_code:
        scheduler_scale.main()
    assert exit_code.value.code == 2
    assert "queue shards" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_executor_pool_layout_preserves_total_slots_across_queue_peers() -> None:
    from tests.integration.scheduler.test_gateway_capacity_jobs import (
        _executor_layout,
        _gateway_queues,
    )

    queues = _gateway_queues(10, 5)
    routing, slots = _executor_layout(queues, 32, 'per-queue')
    assert slots == {'ha-0': 7, 'ha-1': 7, 'ha-2': 6, 'ha-3': 6, 'ha-4': 6}
    assert [routing[q] for q in queues] == list(slots) * 2
    routing, slots = _executor_layout(queues, 32, 'shared')
    assert slots == {'ha': 32}
    assert set(routing.values()) == {'ha'}
    with pytest.raises(ValueError, match='slot'):
        _executor_layout(queues, 4, 'per-queue')


def test_per_queue_pool_rejects_insufficient_total_capacity(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.setattr(sys, 'argv', [
        'scheduler_scale', '--workload', 'capacity', '--job-shape', 'single',
        '--gateways', '10', '--queue-shards', '5', '--executor-pools', 'per-queue',
        '--capacity', '4', '--output-dir', str(tmp_path),
    ])
    with pytest.raises(SystemExit) as error:
        scheduler_scale.main()
    assert error.value.code == 2
    assert 'at least one slot per pool' in capsys.readouterr().err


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
    assert spawn.call_args.kwargs["env"]["MARIE_SUSPENSION_HA_TRAFFIC"] == "windowed"


async def test_rolling_traffic_refills_while_a_slow_workflow_is_pending() -> None:
    from tests.integration.scheduler.test_gateway_suspension_ha import (
        run_rolling_traffic,
    )

    probe = "dag-3"
    submitted = [probe]
    resumed = {}
    checkpoints = []
    wake_offsets = []

    async def poll(dags):
        assert len(dags) <= 3
        rows = []
        for dag in dags:
            if dag == probe and len(submitted) < 7:
                rows.append((dag, "active", None))
            elif resumed.get(dag) == 2:
                rows.append((dag, "completed", None))
            else:
                rows.append((dag, "suspended", {"dag_id": dag}))
                if dag in resumed:
                    resumed[dag] += 1
        return rows

    async def submit(i):
        dag = f"dag-{i}"
        assert dag not in submitted
        submitted.append(dag)
        return dag

    async def resume(waits, offset):
        wake_offsets.extend(range(offset, offset + len(waits)))
        for wait in waits:
            dag = wait["dag_id"]
            assert dag not in resumed
            resumed[dag] = 1

    async def checkpoint(label):
        checkpoints.append(label)

    async with asyncio.timeout(3):
        result = await run_rolling_traffic(
            [probe],
            3,
            14,
            3,
            poll=poll,
            submit=submit,
            resume=resume,
            checkpoint=checkpoint,
        )
    assert submitted == [f"dag-{i}" for i in range(3, 14)]
    assert set(resumed) == set(submitted)
    assert wake_offsets == list(range(3, 14))
    assert checkpoints[-1] == "completed_14_workflows"
    assert result["peak_in_flight"] == 3
    assert result["submissions_refilling_live_workflows"] > 0


async def test_rolling_traffic_reaps_pending_submissions_on_wake_failure() -> None:
    from tests.integration.scheduler.test_gateway_suspension_ha import (
        run_rolling_traffic,
    )

    started = asyncio.Event()
    stopped = asyncio.Event()

    async def poll(dags):
        return [(dags[0], "suspended", {"dag_id": dags[0]})]

    async def submit(index):
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    async def resume(waits, offset):
        await started.wait()
        raise RuntimeError("wake failed")

    async def checkpoint(label):
        pytest.fail("A failed wake cannot complete a workflow")

    with pytest.raises(ExceptionGroup) as exc:
        await run_rolling_traffic(
            ["probe"],
            3,
            6,
            2,
            poll=poll,
            submit=submit,
            resume=resume,
            checkpoint=checkpoint,
        )
    assert exc.value.subgroup(RuntimeError)
    assert stopped.is_set()


async def test_healthy_rolling_traffic_starts_from_empty_and_honors_offered_limit() -> (
    None
):
    from tests.integration.scheduler.test_gateway_suspension_ha import (
        run_rolling_traffic,
    )

    submitted = []
    resumed = set()
    checkpoints = []

    async def poll(dags):
        assert 0 < len(dags) <= 2
        return [
            (
                (dag, "completed", None)
                if dag in resumed
                else (dag, "suspended", {"dag_id": dag})
            )
            for dag in dags
        ]

    async def submit(index):
        submitted.append(index)
        return str(index)

    async def wake(waits, offset):
        for wait in waits:
            assert wait["dag_id"] not in resumed
            resumed.add(wait["dag_id"])

    async def checkpoint(label):
        checkpoints.append(label)

    result = await run_rolling_traffic(
        [], 0, 7, 2, poll=poll, submit=submit, resume=wake, checkpoint=checkpoint
    )
    assert submitted == list(range(7))
    assert len(resumed) == 7 and result["peak_in_flight"] == 2
    assert checkpoints[-1] == "completed_7_workflows"


@pytest.mark.parametrize("recovered", [False, True])
def test_single_node_capacity_case_requires_healthy_gateway_receipts(
    tmp_path: Path, monkeypatch, recovered: bool
) -> None:
    monkeypatch.setenv("MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR", str(tmp_path))
    case = tmp_path / "case"
    receipts = [
        {
            "gateway": f"gateway-{i}",
            "pid": 10 + i,
            "revision": "abc",
            "lifecycle_events": False,
        }
        for i in range(2)
    ]
    data = {
        "topology": receipts,
        "dags": 10,
        "jobs": 10,
        "capacity_limit": 8,
        "offered_in_flight": 3,
        "queue_shards": 1,
        "executor_pool_mode": "shared",
        "lifecycle_events": False,
        "subscription_verified_jobs": 10,
        "traffic": "rolling",
        "workload_type": "capacity",
        "job_shape": "single",
        "retry_count": 0,
        "killed_attempts": [],
        "recovered_attempts": ["unexpected"] if recovered else [],
    }

    def spawn(command, **kwargs):
        env = kwargs["env"]
        assert env["MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR"] == str(
            tmp_path.resolve()
        )
        assert env["MARIE_SUSPENSION_HA_IN_FLIGHT"] == "3"
        assert env["MARIE_SUSPENSION_HA_QUEUE_SHARDS"] == "1"
        assert env["MARIE_SUSPENSION_HA_LIFECYCLE_EVENTS"] == "0"
        assert env["MARIE_SUSPENSION_HA_WORKLOAD"] == "capacity"
        assert env["MARIE_SUSPENSION_HA_JOB_SHAPE"] == "single"
        Path(env["MARIE_SCHEDULER_SCALE_SERVICE_RECEIPT"]).write_text("1" * 32)
        Path(env["MARIE_SUSPENSION_HA_REPORT"]).write_text(json.dumps(data))
        for r in receipts:
            (case / (r["gateway"] + ".source.json")).write_text(json.dumps(r))
        controller = Mock()
        controller.wait.return_value = 0
        return controller

    monkeypatch.setattr(scheduler_scale.subprocess, "Popen", spawn)
    monkeypatch.setattr(scheduler_scale, "stop_process_group", Mock())
    monkeypatch.setattr(scheduler_scale, "git", Mock(return_value="abc"))
    args = (
        case,
        tmp_path / "scenario.py",
        [tmp_path] * 2,
        10,
        8,
        "case",
        "rolling",
        "capacity",
        "single",
        3,
    )
    if recovered:
        with pytest.raises(RuntimeError, match="lost a gateway or an attempt"):
            scheduler_scale.run_case(*args)
    else:
        result = scheduler_scale.run_case(*args)
        assert (
            result["postgres_storage"]
            == scheduler_scale.service_storage_locations()["postgres_storage"]
        )
        assert result["passed"] and len(result["gateways"]) == 2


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
    'run --rm')
        for argument in "$@"; do
            case "$argument" in *:/owned-pg) mounted=${argument%:/owned-pg} ;; esac
        done
        case "$argument" in
            'mkdir -m 0700 /owned-pg/pgdata') mkdir -m 0700 -- "$mounted/pgdata" ;;
            'find /owned-pg -xdev -mindepth 1 -delete') find "$mounted" -xdev -mindepth 1 -delete ;;
        esac ;;
    'rm --force') exit "${MOCK_DOCKER_RM_STATUS:-0}" ;;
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
    env["MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR"] = str(storage)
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
            assert len(list(storage.iterdir())) == 2
        finally:
            process.terminate()
            assert process.wait(timeout=15) == 143
    assert (tmp_path / "stopped").is_file()
    calls = (tmp_path / "docker.log").read_text()
    assert "rm --force --volumes owned-container" in calls
    assert "network rm owned-network" in calls
    assert not list(storage.iterdir())


@pytest.mark.parametrize("command_status,remove_status", [(0, 0), (3, 0), (0, 1)])
def test_postgres_bind_is_private_and_cleaned_only_after_container_removal(
    tmp_path, monkeypatch, command_status, remove_status
):
    parent = tmp_path / "host storage"
    parent.mkdir(mode=0o750)
    sentinel = parent / "keep"
    sentinel.touch()
    monkeypatch.setenv("MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR", str(parent))
    env = {**fake_docker(tmp_path), "MOCK_DOCKER_RM_STATUS": str(remove_status)}
    device = parent.stat().st_dev
    assert scheduler_scale.service_storage_locations()["postgres_storage"] == {
        "mode": "host_bind",
        "parent": str(parent),
        "device": f"{os.major(device)}:{os.minor(device)}",
    }

    probe = """
import os, sys
from pathlib import Path
parent = Path(os.environ["MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR"])
owned, = parent.glob("marie-postgres-*")
data = owned / "private" / "pgdata"
assert all(path.stat().st_mode & 0o777 == 0o700 for path in [owned, data.parent, data])
(data / "pg_wal").mkdir()
(data / "pg_wal" / "segment").touch()
sys.exit(int(sys.argv[1]))
"""
    result = subprocess.run(
        [
            scheduler_scale.TOOL_DIR / "with_scheduler_test_services.sh",
            sys.executable,
            "-c",
            probe,
            str(command_status),
        ],
        env=env,
    )
    assert parent.stat().st_mode & 0o777 == 0o750
    assert sentinel.exists() and result.returncode == (remove_status or command_status)
    calls = (tmp_path / "docker.log").read_text()
    assert ":/tmp/pgdata" in calls
    assert "--user postgres --cap-drop ALL --security-opt no-new-privileges" in calls
    cleanup = "find /owned-pg -xdev -mindepth 1 -delete"
    if remove_status:
        assert cleanup not in calls
        assert len(list(parent.glob("*/private/pgdata/pg_wal/segment"))) == 1
    else:
        assert calls.index("rm --force --volumes owned-container") < calls.index(
            cleanup
        )
        assert list(parent.iterdir()) == [sentinel]


def test_postgres_cleanup_preserves_replacement_directory(tmp_path: Path) -> None:
    parent = tmp_path / "storage"
    parent.mkdir()
    replacement = parent / "replacement"
    replacement.mkdir()
    sentinel = replacement / "keep"
    sentinel.touch()
    env = {
        **fake_docker(tmp_path),
        "MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR": str(parent),
    }
    replace = """
import os
from pathlib import Path
parent = Path(os.environ["MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR"])
data, = parent.glob("marie-postgres-*/private/pgdata")
data.rename(data.with_name("original"))
data.symlink_to(parent / "replacement", target_is_directory=True)
"""
    result = subprocess.run(
        [
            scheduler_scale.TOOL_DIR / "with_scheduler_test_services.sh",
            sys.executable,
            "-c",
            replace,
        ],
        env=env,
    )
    assert result.returncode == 1 and sentinel.exists()
    assert "find /owned-pg" not in (tmp_path / "docker.log").read_text()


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


def test_interleaved_pytest_marker_preserves_failure_evidence(tmp_path):
    log = tmp_path / "case.log"
    log.write_text('FCapacity failure locations [{"error": "AssertionError","file":"fixture.py","line":5}]\n'
                   'Capacity durable counts {"jobs":50,"effects":49}\n')
    receipt = scheduler_scale.failure_details(log)
    assert receipt["failure_locations"][0]["line"] == 5
    assert receipt["durable_counts"] == {"jobs": 50, "effects": 49}


def test_failure_receipt_preserves_sampler_cause_and_namespace_cleanup(tmp_path, capsys):
    import grpc

    from tests.integration.scheduler.test_gateway_capacity_jobs import _delete_namespace

    class Deadline(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.DEADLINE_EXCEEDED

    etcd = Mock()
    etcd.delete_prefix.side_effect = ValueError("private cleanup details")
    try:
        try:
            raise Deadline("private transport details")
        except Deadline as err:
            try:
                raise ExceptionGroup("task failed", [err])
            except ExceptionGroup as primary:
                _delete_namespace(etcd, type(primary), primary, primary.__traceback__)
    except BaseExceptionGroup as failures:
        scheduler_scale.pytest_exception_interact(
            None, SimpleNamespace(excinfo=SimpleNamespace(value=failures)), SimpleNamespace(failed=True)
        )
    log = tmp_path / "private.log"
    log.write_text(capsys.readouterr().out)
    details = scheduler_scale.failure_details(log)
    assert [(r["error"], r.get("grpc_status")) for r in details["failure_locations"]] == [
        ("Deadline", "DEADLINE_EXCEEDED"), ("ValueError", None),
    ]
    assert "private" not in json.dumps(details)


@pytest.mark.parametrize("failures", [1, 3])
async def test_ticket_observation_recovers_or_fails_closed(monkeypatch, failures):
    from etcd3.exceptions import ConnectionTimeoutError

    from tests.integration.scheduler.test_gateway_capacity_jobs import (
        TicketObservationUnavailable,
        _TicketObserver,
    )

    clients = []
    def open_client(**kwargs):
        client = Mock()
        if len(clients) < failures:
            client.get.side_effect = ConnectionTimeoutError()
        else:
            client.get.return_value = (b"2", None)
        clients.append(client)
        return client

    observer = _TicketObserver(12345, {"ha": b"/owned/semaphores/ha/count"})
    monkeypatch.setattr("etcd3.client", open_client)
    if failures == 3:
        with pytest.raises(TicketObservationUnavailable) as failed:
            await observer.sample()
        assert isinstance(failed.value.__cause__, ConnectionTimeoutError)
        assert observer.summary()["status"] == "unavailable"
    else:
        assert await observer.sample() == {"ha": 2}
        assert observer.summary()["status"] == "recovered_with_gaps"
    assert observer.summary()["missed_samples"] == failures
    assert observer.summary()["reconnect_attempts"] == len(clients) - 1
    assert observer.summary()["max_blind_seconds"] > 0
    observer.close()
    assert all(client.close.call_count == 1 for client in clients)


async def test_preloaded_jobs_are_all_accepted_before_capacity_grant() -> None:
    from tests.integration.scheduler.test_gateway_capacity_jobs import _run_jobs

    accepted = []
    notifications = asyncio.Queue()
    granted = False

    class Listener:
        async def notifies(self):
            while True:
                yield await notifications.get()

    async def submit(port, token, index, run_id):
        assert not granted
        accepted.append(str(index))
        return str(index)

    async def grant(dag_ids):
        nonlocal granted
        assert set(dag_ids) == set(accepted) == {str(i) for i in range(8)}
        granted = True
        started = asyncio.get_running_loop().time()
        for dag_id in dag_ids:
            await notifications.put(
                SimpleNamespace(
                    payload=json.dumps({'dag_id': dag_id, 'state': 'completed'})
                )
            )
        return started

    async def read_tickets():
        return {'ha': 0}

    results, done, _, grant_at = await asyncio.wait_for(
        _run_jobs(
            submit,
            Listener(),
            [1, 2],
            ['a', 'b'],
            8,
            2,
            'preload',
            read_tickets,
            grant,
        ),
        timeout=3,
    )
    assert max(s[3] for s in results.values()) <= grant_at <= min(done.values())


def test_only_suspension_cases_override_scheduler_timings() -> None:
    from tests.integration.scheduler._gateway_suspension_ha_worker import (
        _scheduler_mode_options,
    )

    assert _scheduler_mode_options(single_job=True, lifecycle_events=True) == {
        'event_bus_enabled': True,
    }
    assert _scheduler_mode_options(single_job=False, lifecycle_events=False) == {
        'lease_ttl_seconds': 2,
        'run_ttl_seconds': 6,
        'run_lease_renewal_interval_seconds': 1,
        'maintenance_interval': 1,
    }


def test_capacity_lifecycle_router_uses_scheduler_pool_and_notifications():
    from tests.integration.scheduler._gateway_suspension_ha_worker import (
        _capacity_router,
    )

    scheduler = Mock()
    assert _capacity_router(scheduler, False) is None
    scheduler.notification_service.register_handler.assert_not_called()
    router = _capacity_router(scheduler, True)
    assert router.pool is scheduler.repository._pool
    assert router.concurrency == 10 and router.poll_seconds == 1
    assert [
        call.args
        for call in scheduler.notification_service.register_handler.call_args_list
    ] == [('event_bus', router.wake), ('event_delivery', router.wake)]


@pytest.mark.parametrize('bad', ['duplicate', 'scope', 'off', 'unexpected', None])
async def test_capacity_lifecycle_receipts_require_one_owned_occurrence_per_phase(bad):
    from unittest.mock import AsyncMock

    from tests.integration.scheduler.test_gateway_capacity_jobs import (
        _verify_lifecycle_events,
    )

    phases = ['scheduled', 'started', 'completed']
    rows = [(phase, 3, 3, True) for phase in phases]
    if bad == 'duplicate':
        rows[0] = ('scheduled', 3, 2, True)
    elif bad == 'scope':
        rows[0] = ('scheduled', 3, 3, False)
    elif bad == 'unexpected':
        rows.append(('accepted', 3, 3, True))
    conn = AsyncMock()
    conn.fetch.return_value = rows
    if bad:
        with pytest.raises(AssertionError):
            await _verify_lifecycle_events(
                conn, 3, enabled=bad != 'off', accepted=False
            )
    else:
        assert await _verify_lifecycle_events(
            conn, 3, enabled=True, accepted=False
        ) == dict.fromkeys(phases, 3)
        conn.fetch.return_value = rows + [('accepted', 3, 3, True)]
        assert (await _verify_lifecycle_events(conn, 3, enabled=True, accepted=True))[
            'accepted'
        ] == 3
        conn.fetch.return_value = []
        assert (
            await _verify_lifecycle_events(conn, 3, enabled=False, accepted=False) == {}
        )


def test_scheduler_timing_summary_uses_observed_values_from_every_gateway() -> None:
    timing = {
        'lease_ttl_seconds': 5,
        'run_ttl_seconds': 60,
        'run_lease_renewal_interval_seconds': 20,
        'maintenance_interval': 60,
    }
    current = {'scheduler_timings': timing}
    other = {'scheduler_timings': dict(timing, run_ttl_seconds=90)}
    assert scheduler_scale.scheduler_timing_summary([{}, {}]) == 'unrecorded'
    assert scheduler_scale.scheduler_timing_summary([current, {}]) == 'unrecorded'
    assert scheduler_scale.scheduler_timing_summary([current, current]) == '5/60/20/60'
    assert (
        scheduler_scale.scheduler_timing_summary([current, other]) == 'varies by gateway'
    )


def test_lifecycle_comparison_labels_historical_reports_and_optional_acceptance():
    rows = []
    for mode in (None, False, True):
        report = dict(
            run_id='sample',
            baseline='base',
            candidate='candidate',
            job_shape='single',
            gateway_count=2,
            capacity=2,
            cases=[
                dict(
                    layout='candidate',
                    submissions=10,
                    passed=False,
                    workload={'publish_accepted_event': mode is True},
                )
            ],
        )
        if mode is not None:
            report['lifecycle_events'] = mode
        rows.append(scheduler_scale.comparison_table([report]).splitlines()[-1])
    assert '| single | unrecorded |' in rows[0]
    assert '| single | off |' in rows[1]
    assert '| single | on (+accepted) |' in rows[2]


@pytest.mark.parametrize('mode', ['on', 'off'])
def test_lifecycle_cli_rejects_suspension_before_provisioning(
    tmp_path, monkeypatch, capsys, mode
):
    monkeypatch.setattr(
        sys,
        'argv',
        ['scheduler_scale', '--lifecycle-events', mode, '--output-dir', str(tmp_path)],
    )
    with pytest.raises(SystemExit) as error:
        scheduler_scale.main()
    assert (
        error.value.code == 2
        and 'requires --workload capacity --job-shape single' in capsys.readouterr().err
    )
    assert not list(tmp_path.iterdir())
