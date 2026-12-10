"""Compare scheduler revisions using the same multi-process HTTP failover workload."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid4

TOOL_DIR = Path(__file__).resolve().parent
REPO = TOOL_DIR.parents[1]
SCENARIO = Path("tests/integration/scheduler/test_gateway_suspension_ha.py")
CAPACITY_SHAPES = {"single": 1, "diamond": 4}
SINGLE_SCENARIO = SCENARIO.with_name("test_gateway_capacity_jobs.py")
WORKER_FIXTURE = SCENARIO.with_name("_gateway_suspension_ha_worker.py")

HARNESS_FILES = (
    Path("pytest.ini"),
    Path("tests/__init__.py"),
    Path("tests/events/runtime_identity.py"),
    Path("tests/integration/__init__.py"),
    SCENARIO.with_name("__init__.py"),
    SCENARIO.with_name("_queue_consumer_harness.py"),
    SCENARIO,
    WORKER_FIXTURE,
    Path("tools/__init__.py"),
    Path("tools/stress/__init__.py"),
    Path("tools/stress/gateway_e2e_reporting.py"),
    Path("tools/stress/gateway_e2e_stresser.py"),
    Path("tools/stress/scheduler_scale_submit.py"),
    Path("tools/stress/scheduler_scale.py"),
    Path("tools/stress/with_scheduler_test_services.sh"),
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def snapshot_harness(
    source: Path, destination: Path, revision: str, shape: str
) -> dict:
    """Capture the controller and its fixture imports before starting any case."""
    files = (
        (*HARNESS_FILES, SINGLE_SCENARIO) if shape in CAPACITY_SHAPES else HARNESS_FILES
    )
    hashes = {}
    for path in files:
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source / path, target)
        hashes[str(path)] = hashlib.sha256(target.read_bytes()).hexdigest()

    committed = {}
    entries = git(source, "ls-tree", "-r", revision, "--", *map(str, files))
    for entry in entries.splitlines():
        metadata, name = entry.split("\t", 1)
        mode, _, blob = metadata.split()
        committed[name] = (mode, blob)
    blobs = git(
        source, "hash-object", "--no-filters", *(str(destination / p) for p in files)
    ).splitlines()
    mismatches = []
    for path, blob in zip(files, blobs, strict=True):
        mode = "100755" if (destination / path).stat().st_mode & 0o100 else "100644"
        if committed.get(str(path)) != (mode, blob):
            mismatches.append(str(path))
    return {
        "harness_revision": revision,
        "harness_sha256": hashes,
        "harness_matches_revision": not mismatches,
        "harness_revision_mismatches": sorted(mismatches),
    }


def run_gateway(settings: dict) -> None:
    """Load the assigned revision before the spawned process imports the gateway."""
    slot = int(settings["name"].split("-")[1])
    root = Path(json.loads(os.environ["MARIE_SCALE_CHECKOUTS"])[slot])
    sys.path.insert(0, str(root))
    os.chdir(root)
    os.environ["MARIE_PSQL_DIR"] = str(root / "config/psql")
    os.environ["MARIE_SCHEMA_DIR"] = str(root / "config/psql/schema")

    from marie.scheduler import psql

    source = Path(psql.__file__).resolve()
    if source != root / "marie/scheduler/psql.py":
        raise RuntimeError("Gateway imported the wrong scheduler checkout")
    Path(settings["log"]).with_suffix(".source.json").write_text(
        json.dumps(
            {
                "gateway": settings["name"],
                "pid": os.getpid(),
                "revision": git(root, "rev-parse", "HEAD"),
                "scheduler_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                **(
                    {"lifecycle_events": settings.get("lifecycle_events", False)}
                    if settings.get("job_shape") in CAPACITY_SHAPES
                    else {}
                ),
            }
        )
    )
    # Both scheduler revisions run the same executor and HTTP gateway fixture.
    runpy.run_path(str(REPO / WORKER_FIXTURE))["run_gateway"](settings)


def pytest_collection_modifyitems(items: list) -> None:
    """Select the child entry point in the isolated copy of the HA scenario."""
    for item in items:
        if Path(item.module.__file__) in (REPO / SCENARIO, REPO / SINGLE_SCENARIO):
            item.module.run_gateway = run_gateway


def pytest_exception_interact(node, call, report) -> None:
    """Keep source locations for failed cases without printing request data."""
    if not report.failed or call.excinfo is None:
        return
    import grpc

    locations = []
    seen = set()

    def collect(error) -> None:
        if id(error) in seen or len(locations) >= 12:
            return
        seen.add(id(error))
        cause = error.__cause__
        if cause is None and not error.__suppress_context__:
            cause = error.__context__
        if cause is not None:
            collect(cause)
        if isinstance(error, BaseExceptionGroup):
            for child in error.exceptions:
                collect(child)
            return
        trace = error.__traceback__
        if trace is None or len(locations) >= 12:
            return
        fixture = None
        while trace.tb_next is not None:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name in (SCENARIO.name, SINGLE_SCENARIO.name):
                fixture = {"fixture_file": name, "fixture_line": trace.tb_lineno}
            trace = trace.tb_next
        location = {
            "error": type(error).__name__,
            "file": Path(trace.tb_frame.f_code.co_filename).name,
            "line": trace.tb_lineno,
            **(fixture or {}),
        }
        if isinstance(error, grpc.RpcError) and isinstance(
            code := getattr(error, "code", lambda: None)(), grpc.StatusCode
        ):
            location["grpc_status"] = code.name
        locations.append(location)

    collect(call.excinfo.value)
    print("Capacity failure locations " + json.dumps(locations), flush=True)


def etcd_counters(port: int) -> dict[str, float]:
    names = {
        "etcd_server_range_duration_seconds_count": "range_count",
        "etcd_server_range_duration_seconds_sum": "range_seconds",
        "etcd_server_apply_duration_seconds_count": "txn_apply_count",
        "etcd_server_apply_duration_seconds_sum": "txn_apply_seconds",
        "etcd_server_slow_apply_total": "slow_apply_count",
        "etcd_disk_wal_fsync_duration_seconds_count": "wal_fsync_count",
        "etcd_disk_wal_fsync_duration_seconds_sum": "wal_fsync_seconds",
    }
    values = dict.fromkeys(names.values(), 0.0)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("GET", "/metrics")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("etcd metrics unavailable")
        saw_wal = False
        for line in response:
            if not line.startswith(b"etcd_"):
                continue
            series, value = line.decode().split(maxsplit=1)
            name, _, labels = series.partition("{")
            key = names.get(name)
            if key is None or (key.startswith("txn_") and 'op="Txn"' not in labels):
                continue
            values[key] += float(value)
            if key == "wal_fsync_count":
                saw_wal = True
        if not saw_wal:
            raise ValueError("etcd WAL metrics unavailable")
        return values
    finally:
        connection.close()


def sample_etcd() -> dict[str, float] | None:
    try:
        return etcd_counters(int(os.environ["MARIE_SUSPENSION_HA_ETCD_PORT"]))
    except (OSError, http.client.HTTPException, ValueError):
        return None


def service_storage_locations() -> dict[str, dict[str, str]]:
    locations = {"etcd_storage": {"mode": "docker_default"}}
    for service in ("etcd", "postgres"):
        if parent := os.environ.get(
            f"MARIE_SCHEDULER_TEST_{service.upper()}_STORAGE_DIR"
        ):
            path = Path(parent).resolve(strict=True)
            device = path.stat().st_dev
            locations[f"{service}_storage"] = {
                "mode": "host_bind",
                "parent": str(path),
                "device": f"{os.major(device)}:{os.minor(device)}",
            }
    return locations


def pytest_sessionstart(session) -> None:
    if os.environ.get("MARIE_SCHEDULER_SCALE_ETCD_METRICS"):
        session.scale_etcd_before = sample_etcd()


def pytest_sessionfinish(session, exitstatus: int) -> None:
    if destination := os.environ.get("MARIE_SCHEDULER_SCALE_ETCD_METRICS"):
        before = session.scale_etcd_before
        after = sample_etcd()
        deltas = (
            {key: value - before[key] for key, value in after.items()}
            if before is not None and after is not None
            else None
        )
        Path(destination).write_text(json.dumps(deltas))


def stop_process_group(process: subprocess.Popen) -> None:
    """Reap the run's gateways even if pytest was interrupted during startup."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    # The service wrapper reaps its pytest group and removes both containers.
    deadline = monotonic() + 60
    while monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def failure_details(log_file: Path) -> dict:
    details = {}
    with log_file.open(errors="replace") as log:
        for line in log:
            # Pytest can emit a result marker before a captured diagnostic line.
            line = re.sub(r"^[.FEsxX]+(?=Capacity |HA )", "", line)
            if line.startswith("Capacity durable counts "):
                details["durable_counts"] = json.loads(
                    line.removeprefix("Capacity durable counts ")
                )
            if line.startswith("Capacity ticket sampling "):
                details["ticket_observation"] = json.loads(
                    line.removeprefix("Capacity ticket sampling ")
                )
            if line.startswith("Capacity failure locations "):
                details["failure_locations"] = json.loads(
                    line.removeprefix("Capacity failure locations ")
                )
            rejection = re.search(
                r"Fixture submission (\d+) failed \(([A-Z_a-z0-9]+)\)", line
            )
            if rejection and "first_submission_error" not in details:
                error = {"index": int(rejection[1]), "type": rejection[2]}
                timing = re.match(
                    r" phase=(preparing|acquiring_connection|pool_wait|connecting|connected|"
                    r"writing_request|awaiting_response|reading_response|response_read)"
                    r" elapsed_ms=(\d+) phase_ms=(\d+) pool_ms=(\d+) connect_ms=(\d+)\b",
                    line[rejection.end() :],
                )
                if timing:
                    error["phase"] = timing[1]
                    for key, value in zip(
                        ("elapsed_ms", "phase_ms", "pool_ms", "connect_ms"),
                        timing.groups()[1:],
                    ):
                        error[key] = int(value)
                details["first_submission_error"] = error
            if line.startswith("Capacity completions "):
                details["last_completed"] = int(line.split()[2].split("/")[0])
            if line.startswith("HA phase "):
                details["last_checkpoint"] = line.split(",", 1)[0].removeprefix(
                    "HA phase "
                )
            if line.startswith("HA FAILURE "):
                counts = json.loads(line.removeprefix("HA FAILURE "))
                details["job_states"] = dict(counts["jobs"])
                details["dispatches"] = dict(counts["dispatch"])
                details["worker_errors"] = len(counts["errors"])
    return details


def run_case(
    case_dir: Path,
    scenario: Path,
    roots: list[Path],
    submissions: int,
    capacity: int,
    case_id: str,
    traffic: str = "windowed",
    workload_type: str = "failover",
    job_shape: str = "suspension",
    in_flight: int | None = None,
    queue_shards: int = 1,
    lifecycle_events: bool = False,
    executor_pools: str = "shared",
) -> dict:
    case_dir.mkdir()
    report = case_dir / "ha-report.json"
    service_receipt = case_dir / "service-id"
    metrics = case_dir / "etcd-metrics.json"
    parent = roots[0]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            filter(
                None, (str(TOOL_DIR), str(REPO), str(parent), os.getenv("PYTHONPATH"))
            )
        ),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MARIE_SCHEDULER_SCALE_SERVICE_RECEIPT=str(service_receipt),
        MARIE_SCHEDULER_SCALE_ETCD_METRICS=str(metrics),
        MARIE_SCALE_CHECKOUTS=json.dumps([str(root) for root in roots]),
        MARIE_PSQL_DIR=str(parent / "config/psql"),
        MARIE_SCHEMA_DIR=str(parent / "config/psql/schema"),
        MARIE_SUSPENSION_HA_GATEWAYS=str(len(roots)),
        MARIE_SUSPENSION_HA_DAGS=str(submissions),
        MARIE_SUSPENSION_HA_CAPACITY=str(capacity),
        MARIE_SUSPENSION_HA_QUEUE_SHARDS=str(queue_shards),
        MARIE_SUSPENSION_HA_EXECUTOR_POOLS=executor_pools,
        MARIE_SUSPENSION_HA_LIFECYCLE_EVENTS=str(int(lifecycle_events)),
        MARIE_SUSPENSION_HA_TRAFFIC=traffic,
        MARIE_SUSPENSION_HA_WORKLOAD=workload_type,
        MARIE_SUSPENSION_HA_JOB_SHAPE=job_shape,
        MARIE_SUSPENSION_HA_STRESS_CLIENT="1",
        MARIE_SUSPENSION_HA_REPORT=str(report),
        MARIE_SUSPENSION_HA_RUN_ID=case_id,
    )
    if in_flight is not None:
        env["MARIE_SUSPENSION_HA_IN_FLIGHT"] = str(in_flight)
    storage = service_storage_locations()
    for service in ("etcd", "postgres"):
        placement = storage.get(f"{service}_storage", {})
        if "parent" in placement:
            env[f"MARIE_SCHEDULER_TEST_{service.upper()}_STORAGE_DIR"] = placement[
                "parent"
            ]
    command = [
        str(TOOL_DIR / "with_scheduler_test_services.sh"),
        sys.executable,
        "-P",
        "-m",
        "pytest",
        "--noconftest",
        "-q",
        "-s",
        "--disable-warnings",
        "--tb=short",
        "-p",
        "scheduler_scale",
        "-c",
        str(REPO / "pytest.ini"),
        f"--basetemp={case_dir / 'pytest'}",
        str(scenario),
    ]
    with (case_dir / "pytest.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=parent,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait()
        finally:
            stop_process_group(process)
    result = {"exit_code": code, "passed": False}
    if service_receipt.is_file():
        result["service_instance_id"] = UUID(service_receipt.read_text().strip()).hex
        result.update(storage)
    if metrics.is_file():
        result["etcd_metrics_delta"] = json.loads(metrics.read_text())
    if code or not report.is_file():
        return {**result, **failure_details(case_dir / "pytest.log")}
    if "service_instance_id" not in result:
        raise RuntimeError("Missing disposable service identity")
    data = json.loads(report.read_text())
    receipts = [
        json.loads(path.read_text()) for path in case_dir.rglob("*.source.json")
    ]
    topology = {(g["gateway"], g["pid"]) for g in data["topology"]}
    if topology != {(g["gateway"], g["pid"]) for g in receipts} or len(topology) != len(
        roots
    ) + int(workload_type == "failover"):
        raise RuntimeError("Gateway provenance disagrees with the live topology")
    if workload_type == "capacity":
        expected_gateways = {f"gateway-{i}" for i in range(len(roots))}
        if (
            {name for name, pid in topology} != expected_gateways
            or len({pid for name, pid in topology}) != len(roots)
            or data["killed_attempts"]
            or data["recovered_attempts"]
            or data["retry_count"]
        ):
            raise RuntimeError("Healthy capacity case lost a gateway or an attempt")
    for receipt in receipts:
        slot = int(receipt["gateway"].split("-")[1])
        if (
            job_shape in CAPACITY_SHAPES
            and receipt["lifecycle_events"] is not lifecycle_events
        ):
            raise RuntimeError(
                "Gateway lifecycle publication mode differs from the workload"
            )
        if receipt["revision"] != git(roots[slot], "rev-parse", "HEAD"):
            raise RuntimeError("Gateway is running an unexpected revision")
    if (
        data["dags"] != submissions
        or data["jobs"] != submissions * CAPACITY_SHAPES.get(job_shape, 3)
        or data["capacity_limit"] != capacity
        or data["traffic"] != traffic
        or data["workload_type"] != workload_type
        or data["job_shape"] != job_shape
        or (
            job_shape in CAPACITY_SHAPES
            and (
                data["lifecycle_events"] is not lifecycle_events
                or data["queue_shards"] != queue_shards
                or data["executor_pool_mode"] != executor_pools
                or data["subscription_verified_jobs"] != data["jobs"]
            )
        )
        or (in_flight is not None and data["offered_in_flight"] != in_flight)
    ):
        raise RuntimeError("Verified workload differs from the requested dimensions")
    return {
        **result,
        "passed": True,
        "gateways": sorted(receipts, key=lambda r: r["gateway"]),
        "workload": data,
    }


def scheduler_timing_summary(topology: list[dict]) -> str:
    if not topology or any("scheduler_timings" not in gateway for gateway in topology):
        return "unrecorded"
    fields = (
        "lease_ttl_seconds",
        "run_ttl_seconds",
        "run_lease_renewal_interval_seconds",
        "maintenance_interval",
    )
    values = {
        "/".join(f"{gateway['scheduler_timings'][field]:g}" for field in fields)
        for gateway in topology
    }
    return values.pop() if len(values) == 1 else "varies by gateway"


def comparison_table(suites: list[dict]) -> str:
    lines = [
        f"{suite['run_id']} · {suite['baseline'][:8]} → {suite['candidate'][:8]}"
        + (" · incomplete" if suite.get("status") == "running" else "")
        for suite in suites
    ] + [
        "",
        "| Run | Layout | Workload | Job shape | Lifecycle events | Acquire/run/renew/maintenance (s) | Traffic | In flight | HTTP jobs | Gateways | Queue shards | Executor pools | Slots | Result | Workflows/s | Nodes/s | Preloaded drain jobs/s | Submit p50/p95 (ms) | Resume or dispatch p50/p95 (ms) | Killed/recovered |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite in suites:
        for case in suite["cases"]:
            shape = suite.get("job_shape", "suspension")
            event_mode = "—"
            if shape in CAPACITY_SHAPES:
                event_mode = {True: "on", False: "off", None: "unrecorded"}[
                    suite.get("lifecycle_events")
                ]
                if case.get("workload", {}).get("publish_accepted_event"):
                    event_mode += " (+accepted)"
            row = [
                suite["run_id"],
                case["layout"],
                suite.get("workload_type", "failover"),
                shape,
                event_mode,
                (
                    scheduler_timing_summary(
                        case.get("workload", {}).get("topology", [])
                    )
                    if shape in CAPACITY_SHAPES
                    else "—"
                ),
                suite.get("traffic", "windowed"),
                suite.get(
                    "in_flight", max(suite["gateway_count"], 4 * suite["capacity"])
                ),
                case["submissions"],
                suite["gateway_count"],
                suite.get("queue_shards", 1),
                suite.get("executor_pool_mode", "shared"),
                suite["capacity"],
            ]
            if case["passed"]:
                w = case["workload"]
                row.extend(
                    [
                        (
                            "pass (sampling gaps)"
                            if w.get("ticket_observation", {}).get("missed_samples")
                            else "pass"
                        ),
                        f"{w['workflows_per_second']:.2f}",
                        f"{w['nodes_per_second']:.2f}",
                        (
                            f"{w['drain_jobs_per_second']:.2f}"
                            if 'drain_jobs_per_second' in w
                            else '—'
                        ),
                    ]
                )
                for key in (
                    "submission_latency_seconds",
                    (
                        "enqueue_to_dispatch_latency_seconds"
                        if shape in CAPACITY_SHAPES
                        else "continuation_latency_seconds"
                    ),
                ):
                    row.append(
                        f"{1000 * w[key]['p50']:.1f} / {1000 * w[key]['p95']:.1f}"
                        + (
                            (" dispatch" if shape in CAPACITY_SHAPES else " resume")
                            if key != "submission_latency_seconds"
                            else ""
                        )
                    )
                row.append(
                    f"{len(w['killed_attempts'])} / {len(w['recovered_attempts'])}"
                )
            else:
                row.extend(["failed", "—", "—", "—", "—", "—", "—"])
            lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def save_report(output: Path, suite: dict) -> None:
    pending = output / "comparison.tmp"
    pending.write_text(json.dumps(suite, indent=2) + "\n")
    pending.replace(output / "comparison.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="dcfc8a48", help="Baseline Git revision")
    parser.add_argument("--candidate", default="HEAD", help="Candidate Git revision")
    parser.add_argument("--gateways", type=int, default=10)
    parser.add_argument(
        "--lifecycle-events",
        nargs="?",
        choices=("on", "off"),
        const="on",
        help="Publish authenticated lifecycle events in single-job capacity runs (default: off)",
    )
    parser.add_argument(
        "--queue-shards",
        type=int,
        default=1,
        help="Equal groups of subscribed gateways for healthy independent jobs",
    )
    parser.add_argument(
        "--executor-pools",
        choices=("shared", "per-queue"),
        default="shared",
        help="Share all executor slots or divide them between subscribed queues",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        nargs="+",
        default=[30, 1000],
        help="HTTP submissions per stage",
    )
    parser.add_argument("--capacity", type=int, default=8, help="Shared executor slots")
    parser.add_argument(
        "--traffic",
        choices=("windowed", "rolling", "preloaded"),
        help="Submission scheduling; preloaded drains a single-job capacity backlog",
    )
    parser.add_argument(
        "--workload", choices=("failover", "capacity"), default="failover"
    )
    parser.add_argument(
        "--job-shape", choices=("suspension", *CAPACITY_SHAPES), default="suspension"
    )
    parser.add_argument(
        "--in-flight",
        type=int,
        help="Maximum outstanding workflows in a healthy capacity case",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        choices=("baseline", "candidate", "mixed"),
        default=["baseline", "candidate", "mixed"],
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path, help="Parent of the new run directory")
    mode.add_argument(
        "--compare",
        type=Path,
        nargs="+",
        metavar="REPORT",
        help="Display saved comparison JSON files",
    )
    args = parser.parse_args()
    if args.compare:
        print(comparison_table([json.loads(p.read_text()) for p in args.compare]))
        return 0
    executor_capacity = (
        args.workload == "capacity" and args.job_shape in CAPACITY_SHAPES
    )
    if args.lifecycle_events is not None and not executor_capacity:
        parser.error(
            "--lifecycle-events requires --workload capacity --job-shape single or --job-shape diamond"
        )
    if len(set(args.layouts)) != len(args.layouts):
        parser.error("provide each layout once")
    if args.gateways < 2 or args.capacity < 1:
        parser.error("use at least two gateways and one executor slot")
    if (
        args.queue_shards < 1
        or args.gateways % args.queue_shards
        or args.gateways // args.queue_shards < 2
    ):
        parser.error(
            "queue shards must divide the gateway count with at least two gateways per queue"
        )
    if args.queue_shards > 1 and not executor_capacity:
        parser.error(
            "multiple queue shards require --workload capacity --job-shape single or --job-shape diamond"
        )
    if args.executor_pools == "per-queue" and (
        args.queue_shards < 2 or args.capacity < args.queue_shards
    ):
        parser.error(
            "per-queue executor pools require multiple queue shards and at least one slot per pool"
        )
    if args.traffic == "preloaded" and not executor_capacity:
        parser.error(
            "--traffic preloaded requires --workload capacity --job-shape single or --job-shape diamond"
        )
    if args.workload == "capacity":
        if args.traffic == "windowed" or min(args.jobs) < args.gateways:
            parser.error(
                "capacity requires rolling or preloaded traffic and enough submissions to reach every gateway"
            )
        args.traffic = args.traffic or "rolling"
        if args.in_flight is None:
            args.in_flight = 4 * args.capacity
        if args.in_flight < 1:
            parser.error("--in-flight must be positive")
    else:
        if args.job_shape in CAPACITY_SHAPES or args.in_flight is not None:
            parser.error(
                "single or diamond jobs and --in-flight require --workload capacity"
            )
        if min(args.jobs) < max(10, args.gateways + 1, args.capacity + 2):
            parser.error(
                "failover requires enough submissions to reach every gateway and saturate capacity"
            )
        args.traffic = args.traffic or "windowed"
        args.in_flight = max(args.gateways, 4 * args.capacity)
    run_id = (
        datetime.now(timezone.utc).strftime("scale-%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    )
    output = args.output_dir.resolve() / run_id
    revisions = [
        git(REPO, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
        for ref in (args.baseline, args.candidate)
    ]
    output.mkdir(parents=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=run_id + "-") as tmp:
        private = Path(tmp)
        harness = private / "harness"
        revision = git(REPO, "rev-parse", "HEAD")
        manifest = snapshot_harness(REPO, harness, revision, args.job_shape)
        if not manifest["harness_matches_revision"]:
            print(
                "The committed harness revision cannot reconstruct these snapshot files: "
                + ", ".join(manifest["harness_revision_mismatches"]),
                flush=True,
            )
        runner = runpy.run_path(str(harness / "tools/stress/scheduler_scale.py"))
        return runner["run_suite"](args, REPO, revisions, output, private, manifest)


def run_suite(
    args: argparse.Namespace,
    source_repo: Path,
    revisions: list[str],
    output: Path,
    private: Path,
    manifest: dict,
) -> int:
    """Run every arm using this private copy of the harness."""
    run_id = output.name
    lifecycle_events = args.lifecycle_events == "on"
    suite = {
        "run_id": run_id,
        "baseline": revisions[0],
        "candidate": revisions[1],
        **manifest,
        "python": platform.python_version(),
        "host_cpu_count": os.cpu_count(),
        "available_cpus": (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        ),
        "gateway_count": args.gateways,
        "queue_shards": args.queue_shards,
        **(
            {
                "lifecycle_events": lifecycle_events,
                "executor_pool_mode": args.executor_pools,
            }
            if args.job_shape in CAPACITY_SHAPES
            else {}
        ),
        "capacity": args.capacity,
        "traffic": args.traffic,
        "workload_type": args.workload,
        "job_shape": args.job_shape,
        "in_flight": args.in_flight,
        "service_isolation": "fresh_postgres_and_etcd_per_case",
        **service_storage_locations(),
        "sql_profiling": os.environ.get("MARIE_SCHEDULER_SCALE_PROFILE_SQL") == "1",
        "stages": args.jobs,
        "layouts": args.layouts,
        "status": "running",
        "cases": [],
    }
    save_report(output, suite)
    print(f"Results: {output / 'comparison.json'}", flush=True)
    with ExitStack() as cleanup:
        scenario = REPO / (
            SINGLE_SCENARIO if args.job_shape in CAPACITY_SHAPES else SCENARIO
        )
        trees = {}
        for rev in dict.fromkeys(revisions):
            tree = private / rev
            git(source_repo, "worktree", "add", "--quiet", "--detach", str(tree), rev)
            cleanup.callback(git, source_repo, "worktree", "remove", str(tree))
            trees[rev] = tree
        for stage, count in enumerate(args.jobs):
            for layout in args.layouts:
                tag = f"{stage + 1}-{count}-{layout}"
                baseline, candidate = (trees[r] for r in revisions)
                pair = {
                    "baseline": (baseline, baseline),
                    "candidate": (candidate, candidate),
                    "mixed": (baseline, candidate),
                }[layout]
                roots = [pair[i % 2] for i in range(args.gateways)]
                print(f"{tag}: starting {len(roots)} gateways", flush=True)
                started = monotonic()
                directory = private / tag
                try:
                    case = run_case(
                        directory,
                        scenario,
                        roots,
                        count,
                        args.capacity,
                        run_id + "-" + tag,
                        args.traffic,
                        args.workload,
                        args.job_shape,
                        args.in_flight,
                        args.queue_shards,
                        lifecycle_events,
                        args.executor_pools,
                    )
                except RuntimeError as error:
                    case = {"passed": False, "verification_error": str(error)}
                case.update(
                    layout=layout,
                    submissions=count,
                    duration_seconds=monotonic() - started,
                )
                suite["cases"].append(case)
                save_report(output, suite)
                print(
                    f"{tag}: {'passed' if case['passed'] else 'failed'} ({case['duration_seconds']:.1f}s)",
                    flush=True,
                )
    passed = all(case["passed"] for case in suite["cases"])
    suite["status"] = "passed" if passed else "failed"
    save_report(output, suite)
    print(comparison_table([suite]))
    return 0 if passed else 1


if __name__ == "__main__":

    def interrupted(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    raise SystemExit(main())
