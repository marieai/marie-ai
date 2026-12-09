"""Real KVM, scheduler, CloudEvents and Studio HTTP qualification.

Gateway submission/distribution are called in process. JobManager storage and
etcd tickets are fixtures; the worker endpoint, node supervisor, fresh VMs,
encrypted snapshots, database authorization and signed Studio votes are real.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from uuid import uuid4

import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from psycopg.rows import tuple_row

from deploy.firecracker.runner import FirecrackerRunner
from deploy.firecracker.service import authorize_attempt
from deploy.firecracker.supervisor import Supervisor, SupervisorClient
from deploy.firecracker.transport import Channel
from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.events.routing import EventRouter
from marie.events.targets import SchedulerTargetDispatcher
from marie.executor.agent import AgentExecutor
from marie.job.common import JobInfo, JobStatus
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.query_planner import mapper
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    Query,
    QueryPlan,
    QueryPlanRegistry,
)
from marie.scheduler import planner_util, psql
from marie.scheduler.repository import JobRepository
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.studio_identity import install_studio_identity, seed_studio_key
from tests.integration.scheduler._queue_consumer_harness import owned_database
from tests.integration.scheduler.test_gateway_suspension_stress import (
    Tickets,
    WorkerBoundary,
    eventually,
)
from tests.unit.serve.runtimes.gateway.test_marie_gateway_submission import (
    build_gateway,
)


@pytest.fixture(scope="module")
def multicycle_model():
    if not os.getenv("MARIE_INVOICE_FIRECRACKER_ASSETS") or not os.getenv(
        "MARIE_STUDIO_TEST_CHECKOUT"
    ):
        pytest.skip("Requires the invoice KVM profile and a built Studio checkout")
    script = Path(__file__).parents[1] / "agent/firecracker/aimock_multicycle.mjs"
    with subprocess.Popen(
        ["node", str(script)], stdout=subprocess.PIPE, text=True
    ) as server:
        try:
            with DefaultSelector() as selector:
                selector.register(server.stdout, EVENT_READ)
                assert selector.select(10), "AIMock startup timed out"
            url = server.stdout.readline().strip()
            assert url.startswith("http://127.0.0.1:")
            yield url
        finally:
            server.terminate()
            server.wait(timeout=5)


class AgentTickets(Tickets):
    def available_count_all(self) -> dict[str, int]:
        count = super().available_count_all()["stress"]
        return {"stress": count, "agent_executor": count}


class InjectedReceiptLoss(ConnectionResetError):
    pass


class AgentBoundary(WorkerBoundary):
    def __init__(self, pool, tickets, shared, worker):
        super().__init__(pool, tickets, shared)
        self.worker = worker
        self.distributor = GatewayJobDistributor(
            gateway_streamer=self,
            deployment_nodes={"agent_executor": [{"endpoint": "/agent/execute"}]},
        )

    async def process_single_data(self, *, request, send_callback):
        assert request.header.target_executor == "agent_executor"
        completion = []

        async def record(output, error):
            completion.append((output, error))

        await self.worker.__acall__(
            request.header.exec_endpoint,
            completion_callback=record,
            docs=request.docs,
            parameters=request.parameters,
            tracing_context=None,
        )
        ((output, error),) = completion
        if error:
            raise error
        return output

    async def execute(self, job: str, info: JobInfo) -> None:
        blocked = await self.pool.fetchval(
            """SELECT count(*) FROM marie_scheduler.job_dependencies d
            JOIN marie_scheduler.job p ON p.id=d.depends_on_id
            WHERE d.job_id=%s AND p.state NOT IN ('completed','skipped')""",
            job,
        )
        assert blocked == 0
        self.shared["dispatches"].append((job, info.run_attempt_id, info.entrypoint))
        await self.publish(job, info, JobStatus.RUNNING)
        if info.entrypoint.startswith("agent_executor://"):
            pending = JobInfo(
                status=JobStatus.PENDING,
                entrypoint=info.entrypoint,
                metadata=info.metadata,
                run_owner=info.run_owner,
                run_attempt_id=info.run_attempt_id,
            )
            try:
                outcome = await self.distributor.send(
                    job, pending, send_callback=lambda: None
                )
            except InjectedReceiptLoss:
                await self.publish(
                    job,
                    info,
                    JobStatus.FAILED,
                    {"error": "injected lost guest receipt"},
                )
                await self.event_publisher.join()
                self.tickets.release(
                    "agent_executor", job, run_attempt_id=info.run_attempt_id
                )
                return
            assert isinstance(outcome, dict), outcome
        else:
            outcome = {"job_output": {"done": True}}
        status = (
            JobStatus.SUSPENDED if "job_suspension" in outcome else JobStatus.SUCCEEDED
        )
        await self.publish(job, info, status, outcome)
        await self.event_publisher.join()
        if status == JobStatus.SUCCEEDED:
            self.tickets.release("stress", job, run_attempt_id=info.run_attempt_id)


async def studio_vote(
    checkout: Path, environment: dict, review: str, reviewer: str, decision: str
) -> None:
    process = await asyncio.create_subprocess_exec(
        str(checkout / "packages/api/node_modules/.bin/tsx"),
        "--tsconfig",
        str(checkout / "packages/api/tsconfig.json"),
        str(Path(__file__).parents[1] / "agent/studio_review.mts"),
        str(checkout),
        str(review),
        str(reviewer),
        decision,
        env=environment,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), 45)
    except (TimeoutError, asyncio.CancelledError):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await asyncio.wait_for(process.communicate(), 5)
        raise
    assert process.returncode == 0, (stdout + stderr).decode()


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    ("decisions", "lose_receipt"),
    [
        (("approve", "approve"), False),
        (("reject", "approve"), False),
        (("approve", "approve"), True),
    ],
)
async def test_gateway_agent_native_multicycle_review(
    monkeypatch, tmp_path, multicycle_model, decisions, lose_receipt
):
    assets = os.environ.get("MARIE_INVOICE_FIRECRACKER_ASSETS")
    checkout = os.environ.get("MARIE_STUDIO_TEST_CHECKOUT")
    if not assets or not checkout:
        pytest.skip(
            "Set MARIE_INVOICE_FIRECRACKER_ASSETS and MARIE_STUDIO_TEST_CHECKOUT"
        )
    from reportlab.pdfgen.canvas import Canvas

    assets, checkout = Path(assets), Path(checkout)
    started = time.monotonic()
    shared = dict(infos={}, errors=[], dispatches=[])
    lost_effects = []
    send = Channel.send

    def lose_first_receipt(channel, kind, request_id, payload):
        if lose_receipt and kind == "tool_result" and not lost_effects:
            lost_effects.append(json.loads(payload["result"])["effect_id"])
            raise InjectedReceiptLoss(
                "guest transport disconnected after effect commit"
            )
        return send(channel, kind, request_id, payload)

    monkeypatch.setattr(Channel, "send", lose_first_receipt)
    tickets = AgentTickets(2)
    monkeypatch.setattr(psql, "SemaphoreStore", lambda *a, **k: tickets)
    monkeypatch.setattr(APIKeyManager, "_keys", {})
    monkeypatch.setenv("MARIE_ALLOW_PLANNER_REREGISTRATION", "1")
    monkeypatch.delenv("MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT", raising=False)
    monkeypatch.setattr(mapper, "__default_extract_dir__", str(tmp_path))
    monkeypatch.setattr(planner_util, "__default_extract_dir__", str(tmp_path))
    (tmp_path / "base").mkdir()
    (tmp_path / "base/mapper.yml").write_text(
        "model_executors: {}\nserverless_executor: stress\n"
    )
    original_write = planner_util.plan_to_yaml
    monkeypatch.setattr(
        planner_util,
        "plan_to_yaml",
        lambda plan: original_write(plan, str(tmp_path / "plan.yaml")),
    )

    async def no_cron(self):
        pass

    monkeypatch.setattr(JobRepository, "initialize_cron", no_cron)
    ids = [str(uuid4()) for _ in range(3)]

    def plan(info):
        return QueryPlan(
            nodes=[
                Query(
                    task_id=ident,
                    query_str=role,
                    dependencies=[] if i == 0 else [ids[i - 1]],
                    definition=ExecutorEndpointQueryDefinition(
                        endpoint=endpoint,
                        params=(
                            dict(
                                task="Review both proposed invoice notes.",
                                document_id="invoice-17",
                                document_revision=1,
                                input_path="invoice.pdf",
                                input_sha256=hashlib.sha256(
                                    pdf.read_bytes()
                                ).hexdigest(),
                            )
                            if role == "agent"
                            else {}
                        ),
                    ),
                )
                for i, (ident, role, endpoint) in enumerate(
                    zip(
                        ids,
                        ["prepare", "agent", "child"],
                        [
                            "stress://prepare",
                            "agent_executor://agent/execute",
                            "stress://child",
                        ],
                    )
                )
            ]
        )

    planner_name = "suspension-native-" + uuid4().hex
    QueryPlanRegistry.register(planner_name, plan)
    pdf = tmp_path / "invoice.pdf"
    canvas = Canvas(str(pdf))
    canvas.drawString(72, 720, "Invoice total 119.25")
    canvas.save()
    key = Ed25519PrivateKey.generate()
    profile = {
        "capability": "invoice",
        "model": "aimock",
        "model_url": multicycle_model + "/v1/chat/completions",
        "sdk_version": "1.69.0",
    }
    for name in ("firecracker", "kernel", "jailer", "rootfs"):
        with (assets / name).open("rb") as image:
            profile[name + "_sha256"] = hashlib.file_digest(image, "sha256").hexdigest()
    manifest = json.dumps(profile).encode()
    (tmp_path / "profile.json").write_bytes(manifest)
    (tmp_path / "profile.sig").write_bytes(base64.b64encode(key.sign(manifest)))
    digest = hashlib.sha256(manifest).hexdigest()
    runs = tmp_path / "runs"
    runs.mkdir()
    launches, live = [], set()

    @contextmanager
    def launch(identity, slot, seconds, fd):
        assert identity not in live
        live.add(identity)
        launches.append(identity)
        runner = FirecrackerRunner(
            assets / "firecracker", assets / "kernel", assets / "rootfs", runs
        )
        try:
            with runner.open(
                seconds,
                input_image=Path(f"/proc/self/fd/{fd}") if fd is not None else None,
            ) as connection:
                yield connection
        finally:
            live.remove(identity)

    async with owned_database() as (_, conn, config):
        pool = AsyncPostgresConnectionPool()
        await pool.initialize(
            dict(config, min_connections=2, max_connections=8),
            row_factory=tuple_row,
            autocommit=True,
        )
        dsn = f"postgresql://postgres@127.0.0.1:{config['port']}/{config['database']}"
        environment = {
            **os.environ,
            "DATABASE_URL": dsn,
            "DOTENV_CONFIG_PATH": "/dev/null",
        }
        monkeypatch.setenv("MARIE_TEST_INVOICE_DATABASE", dsn)
        monkeypatch.setenv(
            "MARIE_TEST_INVOICE_CHECKPOINT", base64.b64encode(os.urandom(32)).decode()
        )
        ddl = await asyncio.to_thread(
            subprocess.run,
            [
                "pnpm",
                "exec",
                "prisma",
                "migrate",
                "diff",
                "--from-empty",
                "--to-schema",
                "prisma/schema.prisma",
                "--script",
            ],
            cwd=checkout / "packages/@marie/db",
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        statements = re.findall(
            r'CREATE (?:TYPE|TABLE) "marie_studio"\."(?:hitl_(?:request_status|request_type|priority|request|response|notification)|organization_membership(?:_role|_status)?)" [\s\S]*?;',
            ddl.stdout,
        )
        assert len(statements) == 9
        org, tenant = uuid4(), uuid4()
        await pool.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES(%s,'Native',%s,%s)",
            org,
            str(org),
            uuid4(),
        )
        await pool.execute(
            "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES(%s,%s,'Native',%s)",
            tenant,
            org,
            str(tenant),
        )
        with psycopg.connect(dsn) as studio:
            studio.execute("CREATE SCHEMA IF NOT EXISTS marie_studio")
            for statement in statements:
                studio.execute(statement)
            install_studio_identity(studio)
            _, _, reviewer = seed_studio_key(studio, org)
        await pool.execute("SELECT marie_scheduler.install_event_review_completion()")
        loop = asyncio.get_running_loop()

        def authorize(job, attempt, owner, task_digest, *, claim):
            return asyncio.run_coroutine_threadsafe(
                authorize_attempt(
                    pool,
                    "marie_scheduler",
                    job,
                    attempt,
                    owner,
                    task_digest=task_digest,
                    node="native-test",
                    profile=digest,
                    claim=claim,
                ),
                loop,
            ).result(10)

        supervisor = Supervisor(
            os.getuid(),
            digest,
            1,
            partial(authorize, claim=False),
            launch,
            claim=partial(authorize, claim=True),
            capability="invoice",
        )
        path = tmp_path / "control"
        monkeypatch.setattr(
            "deploy.firecracker.supervisor.SupervisorClient",
            lambda *a, **k: SupervisorClient(*a, **k, expected_uid=os.getuid()),
        )
        worker = AgentExecutor(
            firecracker=dict(
                capability="invoice",
                input_root=str(tmp_path),
                checkpoint_key_env="MARIE_TEST_INVOICE_CHECKPOINT",
                database_dsn_env="MARIE_TEST_INVOICE_DATABASE",
                supervisor_socket=str(path),
                profile_dir=str(tmp_path),
                profile_digest=digest,
                profile_public_key=base64.b64encode(
                    key.public_key().public_bytes_raw()
                ).decode(),
                timeout_seconds=45,
            )
        )
        manager = AgentBoundary(pool, tickets, shared, worker)
        scheduler = psql.PostgreSQLJobScheduler(
            dict(
                config,
                gateway_instance_id="native-scheduler",
                queue_names=["stress"],
                maintenance_interval=1,
                run_ttl_seconds=60,
                run_lease_renewal_interval_seconds=1,
                dag_manager={"max_concurrent_dags": 2},
            ),
            manager,
        )
        router_task = None
        stop = threading.Event()
        threads = []
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(str(path))
            listener.listen()
            listener.settimeout(0.1)

            def accept():
                while not stop.is_set():
                    try:
                        control, _ = listener.accept()
                    except TimeoutError:
                        continue

                    def handle(control=control):
                        with control:
                            supervisor.handle(control)

                    thread = threading.Thread(target=handle, daemon=True)
                    threads.append(thread)
                    thread.start()

            node = threading.Thread(target=accept, daemon=True)
            node.start()
            try:
                await scheduler.start()
                scope = dict(organization_id=str(org), tenant_id=str(tenant))
                dispatch = SchedulerTargetDispatcher(
                    scheduler, pool, fabric_group_id="native"
                )
                await dispatch.provision(
                    "native-review",
                    {
                        "type": "human_review",
                        "assigned_user_id": str(reviewer),
                        "title": "Review invoice",
                    },
                    **scope,
                )
                await dispatch.provision(
                    "native-resume",
                    {
                        "type": "resume",
                        "queue": "stress",
                        "fabric_group_id": "native",
                        "approval_binding": "native-review",
                    },
                    **scope,
                )
                router = EventRouter(pool, dispatch, poll_seconds=0.02)
                for name, event_type, target in [
                    ("native-review", "ai.marie.job.suspended.v1", "human_review"),
                    ("native-resume", "ai.marie.review.completed.v1", "resume"),
                ]:
                    await router.save_rule(
                        str(org),
                        str(tenant),
                        dict(
                            name=name,
                            pattern={"type": [event_type]},
                            targets=[
                                {
                                    "id": name,
                                    "type": target,
                                    "binding": name,
                                    "input_path": "$.data",
                                }
                            ],
                        ),
                    )
                router_task = asyncio.create_task(router.run())
                token = KeyGenerator.generate_key("mas_")
                APIKeyManager.add_key(dict(name="native", api_key=token, **scope))
                gateway, _ = build_gateway()
                gateway.job_scheduler = scheduler
                gateway.llm_dispatch_runtime.config.fabric_group_id = "native"
                gateway.event_router = None
                response = await gateway.handle_job_submit_command(
                    dict(
                        api_key=token,
                        action_type="invoke",
                        command="submit",
                        action="submit",
                        name="stress",
                        metadata=dict(
                            project_id="native",
                            ref_type="test",
                            ref_id="invoice",
                            planner=planner_name,
                            op_params=dict(
                                task="Review both proposed invoice notes.",
                                document_id="invoice-17",
                                document_revision=1,
                                input_path="invoice.pdf",
                                input_sha256=hashlib.sha256(
                                    pdf.read_bytes()
                                ).hexdigest(),
                            ),
                        ),
                    )
                )
                assert response.parameters["status"] == "ok", response.parameters
                dag = response.parameters["job_id"]
                session = None
                for generation, decision in enumerate(decisions, 1):

                    async def waiting():
                        return await pool.fetchrow(
                            "SELECT r.id,s.session_id FROM marie_studio.hitl_request r JOIN marie_scheduler.job_suspension s ON s.id=(r.context_data->>'suspension_id')::uuid WHERE s.job_id=%s AND s.generation=%s AND s.cleanup_confirmed_at IS NOT NULL",
                            ids[1],
                            generation,
                        )

                    review, current_session = await eventually(
                        waiting, shared, timeout=65
                    )
                    session = session or current_session
                    assert session == current_session

                    async def drained():
                        return (
                            not live
                            and not tickets.holders
                            and not manager.tasks
                            and not scheduler.active_dags
                        )

                    await eventually(drained, shared)
                    assert list(runs.iterdir()) == []
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.job WHERE state='active' OR (state='suspended' AND (run_owner IS NOT NULL OR run_attempt_id IS NOT NULL OR run_lease_expires_at IS NOT NULL OR lease_owner IS NOT NULL))"
                        )
                        == 0
                    )
                    assert await pool.fetchval(
                        "SELECT state::text FROM marie_scheduler.job WHERE id=%s",
                        ids[2],
                    ) in ("created", "pending")
                    router.stop()
                    await router_task
                    router_task = None
                    await scheduler.stop()
                    await studio_vote(
                        checkout, environment, str(review), str(reviewer), decision
                    )
                    assert not live and list(runs.iterdir()) == []
                    assert (
                        await pool.fetchval(
                            "SELECT state::text FROM marie_scheduler.job WHERE id=%s",
                            ids[1],
                        )
                        == "suspended"
                    )
                    await worker._firecracker.aclose()
                    await scheduler.start()
                    router = EventRouter(pool, dispatch, poll_seconds=0.02)
                    router_task = asyncio.create_task(router.run())

                async def completed():
                    return (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.job WHERE dag_id=%s AND state='completed'",
                            dag,
                        )
                        == 3
                        and not tickets.holders
                        and not manager.tasks
                    )

                await eventually(completed, shared, timeout=65)
                rows = await pool.fetch(
                    "SELECT id,session_id,retry_count FROM marie_scheduler.job WHERE dag_id=%s",
                    dag,
                )
                assert {str(row[0]) for row in rows} == set(ids)
                assert all(
                    row[2] == (int(lose_receipt) if str(row[0]) == ids[1] else 0)
                    for row in rows
                )
                assert next(row[1] for row in rows if str(row[0]) == ids[1]) == session
                assert len(launches) == len(set(launches)) == 3 + int(lose_receipt)
                assert len(shared["dispatches"]) == 5 + int(lose_receipt)
                assert await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.job_attempt WHERE dag_id=%s",
                    dag,
                ) == 5 + int(lose_receipt)
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job_attempt WHERE dag_id=%s AND attempt_state='suspended'",
                        dag,
                    )
                    == 2
                )
                assert await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.job_tool_effect WHERE job_id=%s",
                    ids[1],
                ) == decisions.count("approve")
                assert len(lost_effects) == int(lose_receipt)
                if lost_effects:
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.job_tool_effect WHERE id=%s AND job_id=%s",
                            lost_effects[0],
                            ids[1],
                        )
                        == 1
                    )
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_studio.hitl_response"
                    )
                    == 2
                )
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.review.completed.v1'"
                    )
                    == 2
                )
                assert not live and list(runs.iterdir()) == []
                print(
                    "NATIVE_SUSPENSION "
                    + json.dumps(
                        dict(
                            decisions=decisions,
                            vms=len(launches),
                            attempts=len(shared["dispatches"]),
                            waits=2,
                            effects=decisions.count("approve"),
                            final_tickets=len(tickets.holders),
                            receipt_losses=len(lost_effects),
                            elapsed_seconds=round(time.monotonic() - started, 3),
                        )
                    )
                )
            finally:
                if router_task:
                    router_task.cancel()
                    await asyncio.gather(router_task, return_exceptions=True)
                for task in manager.tasks:
                    task.cancel()
                await asyncio.gather(*manager.tasks, return_exceptions=True)
                await scheduler.stop()
                await manager.event_publisher.stop()
                await worker._firecracker.aclose()
                stop.set()
                await asyncio.to_thread(node.join, 2)
                for thread in threads:
                    await asyncio.to_thread(thread.join, 2)
                await pool.close()
