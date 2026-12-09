"""Native invoice continuation across independently running gateway processes.

Gateway HTTP, scheduler loops, EventRouter, PostgreSQL, etcd semaphores, Studio
HTTP votes, AgentExecutor and native KVM guests are real. The job-manager bridge
and in-process executor forwarding are fixtures. The supervisor runs outside
both gateway processes with test-user peer credentials, without a jailer.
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
from types import SimpleNamespace
from uuid import uuid4

import httpx
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from deploy.firecracker.runner import FirecrackerRunner
from deploy.firecracker.service import authorize_attempt
from deploy.firecracker.supervisor import Supervisor, SupervisorClient
from marie.events.routing import EventRouter
from marie.events.targets import SchedulerTargetDispatcher
from marie.executor.agent import AgentExecutor
from marie.job.common import JobInfo, JobStatus
from marie.job.event_publisher import EventPublisher
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.query_planner.base import ExecutorEndpointQueryDefinition, Query, QueryPlan
from marie.serve.discovery.etcd_client import EtcdClient
from marie.serve.runtimes.gateway.marie.llm_dispatch_runtime import (
    GatewayLlmDispatchRuntime,
)  # noqa: F401
from marie.state.semaphore_store import SemaphoreStore
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.integration.scheduler._queue_consumer_harness import owned_database
from tests.integration.scheduler.test_gateway_suspension_firecracker import (
    multicycle_model as multicycle_model,
)
from tests.integration.scheduler.test_gateway_suspension_firecracker import (
    studio_vote,
)
from tests.integration.scheduler.test_gateway_suspension_ha import (
    free_port,
    install_ha_tables,
    seed_credentials,
    start_gateway,
    until,
)


def native_plan(_info, settings: dict) -> QueryPlan:
    ids = [str(uuid4()) for _ in range(3)]
    return QueryPlan(
        nodes=[
            Query(
                task_id=job,
                query_str=role,
                dependencies=[] if index == 0 else [ids[index - 1]],
                definition=ExecutorEndpointQueryDefinition(
                    endpoint=endpoint,
                    params=settings["native_params"] if role == "agent" else {},
                ),
            )
            for index, (job, role, endpoint) in enumerate(
                zip(
                    ids,
                    ("prepare", "agent", "child"),
                    ("ha://prepare", "agent_executor://agent/execute", "ha://child"),
                )
            )
        ]
    )


def native_worker(pool, etcd, name: str, settings: dict):
    # Production defaults require root; this isolated test authenticates our UID.
    import deploy.firecracker.supervisor as supervisor_module

    supervisor_module.SupervisorClient = partial(
        SupervisorClient, expected_uid=os.getuid()
    )
    if settings.get("crash_after_effect"):
        from marie.scheduler.suspension import SuspensionStore

        publish = SuspensionStore.publish_effect

        async def pause_after_commit(store, suspension_id, **kwargs):
            receipt = await publish(store, suspension_id, **kwargs)
            paused = await pool.fetchval(
                """INSERT INTO public.native_ha_barrier(suspension_id,job_id,gateway,pid,attempt_id,effect_id)
                SELECT id,job_id,%s,%s,%s,%s FROM marie_scheduler.job_suspension
                WHERE id=%s AND id=(SELECT first.id FROM marie_scheduler.job_suspension first WHERE first.job_id=job_suspension.job_id ORDER BY first.created_at,first.id LIMIT 1) ON CONFLICT(suspension_id) DO NOTHING RETURNING true""",
                name,
                os.getpid(),
                kwargs["run_attempt_id"],
                receipt["effect_id"],
                suspension_id,
            )
            if paused:
                # Only receipt delivery is stopped; the real effect has committed.
                await asyncio.Event().wait()
            return receipt

        SuspensionStore.publish_effect = pause_after_commit
    return NativeWorker(pool, etcd, name, settings)


class NativeWorker:
    def __init__(self, pool, etcd, name: str, settings: dict) -> None:
        self.pool, self._etcd_client, self.name = pool, etcd, name
        self.event_publisher = EventPublisher(worker_count=2, publish_blocking=True)
        self.tasks: set[asyncio.Task] = set()
        self.worker = AgentExecutor(firecracker=settings["firecracker"])
        self.distributor = GatewayJobDistributor(
            gateway_streamer=self,
            deployment_nodes={"agent_executor": [{"endpoint": "/agent/execute"}]},
        )

    def job_info_client(self):
        return self

    async def get_info(self, job: str) -> JobInfo | None:
        row = await self.pool.fetchrow(
            "SELECT status,entrypoint,run_owner,run_attempt_id,end_time,runtime_env FROM public.ha_runtime WHERE id=%s",
            job,
        )
        return (
            JobInfo(
                status=JobStatus(row[0]),
                entrypoint=row[1],
                run_owner=row[2],
                run_attempt_id=str(row[3]),
                end_time=row[4],
                runtime_env=row[5],
            )
            if row
            else None
        )

    async def get_job_status(self, job: str) -> JobStatus | None:
        info = await self.get_info(job)
        return info.status if info else None

    async def handle_job_status_notification(self, _payload) -> None:
        pass

    async def process_single_data(self, *, request, send_callback):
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

    async def submit_job(
        self,
        *,
        submission_id,
        entrypoint,
        metadata,
        confirmation_event,
        run_owner,
        run_attempt_id,
        **_kwargs,
    ) -> str:
        await self.pool.execute(
            """INSERT INTO public.ha_runtime(id,status,entrypoint,run_owner,run_attempt_id)
            VALUES(%s,'PENDING',%s,%s,%s) ON CONFLICT(id) DO UPDATE SET status=EXCLUDED.status,
            entrypoint=EXCLUDED.entrypoint,run_owner=EXCLUDED.run_owner,run_attempt_id=EXCLUDED.run_attempt_id,end_time=NULL,runtime_env=NULL""",
            submission_id,
            entrypoint,
            run_owner,
            run_attempt_id,
        )
        info = JobInfo(
            status=JobStatus.PENDING,
            entrypoint=entrypoint,
            metadata=metadata,
            run_owner=run_owner,
            run_attempt_id=run_attempt_id,
        )
        confirmation_event.set()
        task = asyncio.create_task(self.execute(submission_id, info))
        self.tasks.add(task)

        def done(completed):
            self.tasks.discard(completed)
            if not completed.cancelled() and completed.exception() is not None:
                asyncio.create_task(
                    self.pool.execute(
                        "INSERT INTO public.ha_errors(gateway,error) VALUES(%s,%s)",
                        self.name,
                        repr(completed.exception()),
                    )
                )

        task.add_done_callback(done)
        return submission_id

    async def publish(
        self, job: str, info: JobInfo, status: JobStatus, outcome=None
    ) -> None:
        await self.pool.execute(
            "UPDATE public.ha_runtime SET status=%s,end_time=%s,runtime_env=%s WHERE id=%s AND run_attempt_id=%s",
            status.value,
            int(time.time() * 1000) if status.is_attempt_terminal() else None,
            Jsonb(outcome),
            job,
            info.run_attempt_id,
        )
        await self.event_publisher.publish(
            status,
            dict(
                job_id=job,
                run_owner=info.run_owner,
                run_attempt_id=info.run_attempt_id,
                jobinfo_replace_kwargs={"runtime_env": outcome},
            ),
        )
        await self.event_publisher.join()

    async def execute(self, job: str, info: JobInfo) -> None:
        row = await self.pool.fetchval(
            "SELECT to_jsonb(j) FROM marie_scheduler.job j WHERE id=%s", job
        )
        assert (
            row["state"] == "active"
            and row["run_attempt_id"] == info.run_attempt_id
            and row["run_owner"] == info.run_owner
        )
        assert not await self.pool.fetchval(
            """SELECT count(*) FROM marie_scheduler.job_dependencies d
            JOIN marie_scheduler.job p ON p.id=d.depends_on_id WHERE d.job_id=%s AND p.state NOT IN ('completed','skipped')""",
            job,
        )
        await self.pool.execute(
            "INSERT INTO public.ha_dispatch(job_id,dag_id,attempt_id,gateway,pid,suspension_id,endpoint) VALUES(%s,%s,%s,%s,%s,%s,%s)",
            job,
            row["dag_id"],
            info.run_attempt_id,
            self.name,
            os.getpid(),
            row["current_suspension_id"],
            info.entrypoint,
        )
        await self.publish(job, info, JobStatus.RUNNING)
        outcome = (
            await self.distributor.send(job, info, send_callback=lambda: None)
            if info.entrypoint.startswith("agent_executor://")
            else {"job_output": {"prepared": True}}
        )
        status = (
            JobStatus.SUSPENDED if "job_suspension" in outcome else JobStatus.SUCCEEDED
        )
        await self.publish(job, info, status, outcome)
        if status == JobStatus.SUCCEEDED:
            await asyncio.to_thread(
                self.scheduler._semaphore_store.release,
                info.entrypoint.split("://")[0],
                job,
                run_attempt_id=info.run_attempt_id,
                owner=job,
            )

    async def aclose(self) -> None:
        await self.worker.aclose()


@pytest.mark.timeout(300)
@pytest.mark.parametrize("fault_phase", ["during_wait", "after_effect"])
async def test_native_wait_survives_gateway_sigkill(
    tmp_path, monkeypatch, multicycle_model, fault_phase
):
    port = os.getenv("MARIE_SUSPENSION_HA_ETCD_PORT")
    assets = os.getenv("MARIE_INVOICE_FIRECRACKER_ASSETS")
    checkout = os.getenv("MARIE_STUDIO_TEST_CHECKOUT")
    if not port or not assets or not checkout:
        pytest.skip("Requires disposable etcd, invoice KVM assets and built Studio")
    assert int(port) not in (2379, 2380)
    from reportlab.pdfgen.canvas import Canvas

    started = time.monotonic()
    assets, checkout = Path(assets), Path(checkout)
    pdf = tmp_path / "invoice.pdf"
    canvas = Canvas(str(pdf))
    canvas.drawString(72, 720, "Invoice total 119.25")
    canvas.save()
    private = Ed25519PrivateKey.generate()
    profile = {
        "capability": "invoice",
        "model": "aimock",
        "model_url": multicycle_model + "/v1/chat/completions",
        "sdk_version": "1.69.0",
    }
    for name in ("firecracker", "kernel", "jailer", "rootfs"):
        with (assets / name).open("rb") as stream:
            profile[name + "_sha256"] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    manifest = json.dumps(profile).encode()
    (tmp_path / "profile.json").write_bytes(manifest)
    (tmp_path / "profile.sig").write_bytes(base64.b64encode(private.sign(manifest)))
    digest = hashlib.sha256(manifest).hexdigest()
    runs = tmp_path / "runs"
    runs.mkdir()
    launches, live, topology, timeline = [], set(), [], []

    @contextmanager
    def launch(identity, slot, seconds, fd):
        launches.append(identity)
        live.add(identity)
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

    namespace = "native-ha-" + uuid4().hex
    etcd = EtcdClient(
        "127.0.0.1", int(port), namespace=namespace, timeout=3, retry_times=2
    )
    tickets = SemaphoreStore(etcd)
    await asyncio.to_thread(tickets.set_capacity, "ha", 2)
    await asyncio.to_thread(tickets.set_capacity, "agent_executor", 1)
    processes = []
    async with owned_database() as (_, conn, config):
        await install_ha_tables(conn)
        await conn.execute(
            """CREATE TABLE public.native_ha_barrier(
            suspension_id uuid PRIMARY KEY,job_id uuid NOT NULL,gateway text NOT NULL,
            pid integer NOT NULL,attempt_id uuid NOT NULL,effect_id uuid NOT NULL,
            at timestamptz NOT NULL DEFAULT clock_timestamp())"""
        )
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
        monkeypatch.setenv("MARIE_NATIVE_HA_DATABASE", dsn)
        monkeypatch.setenv(
            "MARIE_NATIVE_HA_CHECKPOINT", base64.b64encode(os.urandom(32)).decode()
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
        with psycopg.connect(dsn) as studio:
            studio.execute("CREATE SCHEMA IF NOT EXISTS marie_studio")
            for statement in statements:
                studio.execute(statement)
        scopes, tokens = seed_credentials(config)
        scope = scopes[0]
        reviewer = await pool.fetchval(
            "SELECT user_id FROM marie_studio.organization_membership WHERE organization_id=%s LIMIT 1",
            scope["organization_id"],
        )
        await pool.execute("SELECT marie_scheduler.install_event_review_completion()")
        dispatch = SchedulerTargetDispatcher(
            SimpleNamespace(repository=SimpleNamespace(_pool=pool)),
            pool,
            fabric_group_id="ha",
        )
        await dispatch.provision(
            "native-review",
            {
                "type": "human_review",
                "assigned_user_id": str(reviewer),
                "title": "Native HA invoice",
            },
            **scope,
        )
        await dispatch.provision(
            "native-resume",
            {
                "type": "resume",
                "queue": "ha",
                "fabric_group_id": "ha",
                "approval_binding": "native-review",
            },
            **scope,
        )
        registration = EventRouter(pool, dispatch)
        for alias, kind, target in [
            ("native-review", "ai.marie.job.suspended.v1", "human_review"),
            ("native-resume", "ai.marie.review.completed.v1", "resume"),
        ]:
            await registration.save_rule(
                scope["organization_id"],
                dict(
                    name=alias,
                    pattern={"type": [kind]},
                    targets=[
                        {
                            "id": alias,
                            "type": target,
                            "binding": alias,
                            "input_path": "$.data",
                        }
                    ],
                ),
            )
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
                    node="native-ha-host",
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
        control = tmp_path / "s"
        settings = [
            dict(
                database=config,
                etcd_port=int(port),
                namespace=namespace,
                name=f"native-gateway-{index}",
                port=free_port(),
                artifacts=str(tmp_path / f"gateway-{index}"),
                log=str(tmp_path / f"gateway-{index}.log"),
                scopes=scopes,
                tokens=tokens,
                worker_factory=native_worker,
                plan_factory=native_plan,
                crash_after_effect=fault_phase == "after_effect",
                native_params=dict(
                    task="Review both proposed invoice notes.",
                    document_id="native-ha-invoice",
                    document_revision=1,
                    input_path="invoice.pdf",
                    input_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                ),
                firecracker=dict(
                    capability="invoice",
                    input_root=str(tmp_path),
                    checkpoint_key_env="MARIE_NATIVE_HA_CHECKPOINT",
                    database_dsn_env="MARIE_NATIVE_HA_DATABASE",
                    supervisor_socket=str(control),
                    profile_dir=str(tmp_path),
                    profile_digest=digest,
                    profile_public_key=base64.b64encode(
                        private.public_key().public_bytes_raw()
                    ).decode(),
                    timeout_seconds=45,
                ),
            )
            for index in range(2)
        ]
        stop = threading.Event()
        handlers = []
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(str(control))
            listener.listen()
            listener.settimeout(0.1)

            def serve():
                while not stop.is_set():
                    try:
                        connection, _ = listener.accept()
                    except TimeoutError:
                        continue

                    def handle(connection=connection):
                        with connection:
                            supervisor.handle(connection)

                    thread = threading.Thread(target=handle, daemon=True)
                    handlers.append(thread)
                    thread.start()

            supervisor_thread = threading.Thread(target=serve, daemon=True)
            supervisor_thread.start()
            try:
                async with httpx.AsyncClient(timeout=20) as client:
                    for setting in settings:
                        process, identity = await start_gateway(setting, client)
                        processes.append(process)
                        topology.append(identity)
                    response = await client.post(
                        f"http://127.0.0.1:{settings[0]['port']}/api/v1/invoke",
                        headers={"Authorization": "Bearer " + tokens[0]},
                        json={
                            "parameters": {
                                "invoke_action": {
                                    "command": "job",
                                    "action": "submit",
                                    "action_type": "invoke",
                                    "name": "ha",
                                    "metadata": {
                                        "project_id": "native-ha",
                                        "ref_type": "test",
                                        "ref_id": "invoice",
                                        "planner": "ha-suspension",
                                    },
                                }
                            }
                        },
                    )
                    assert response.status_code == 200, response.text
                    reply = response.json()["parameters"]
                    assert reply["status"] == "ok", reply
                    dag = reply["job_id"]
                    session, job, killed, survivor, barrier = (
                        None,
                        None,
                        None,
                        None,
                        None,
                    )

                    async def no_errors():
                        errors = await pool.fetch("SELECT * FROM public.ha_errors")
                        assert not errors, errors

                    async def drained():
                        await no_errors()
                        holders = await asyncio.to_thread(tickets.list_holders_all)
                        if live or any(holders.values()) or list(runs.iterdir()):
                            return False
                        for index, process in enumerate(processes):
                            if process.is_alive():
                                health = await client.get(
                                    f"http://127.0.0.1:{settings[index]['port']}/_qualification/health"
                                )
                                if health.json()["active_dags"]:
                                    return False
                        return supervisor.slots == {0}

                    async def kill_gateway(origin, *, phase):
                        nonlocal killed, survivor
                        killed = next(
                            index
                            for index, setting in enumerate(settings)
                            if setting["name"] == origin
                        )
                        processes[killed].kill()
                        await asyncio.to_thread(processes[killed].join, 5)
                        assert processes[killed].exitcode == -signal.SIGKILL
                        survivor = 1 - killed
                        health = await client.get(
                            f"http://127.0.0.1:{settings[survivor]['port']}/_qualification/health"
                        )
                        assert health.status_code == 200
                        probe = await client.post(
                            f"http://127.0.0.1:{settings[survivor]['port']}/api/events/put",
                            headers={
                                "Authorization": "Bearer " + tokens[0],
                                "Content-Type": "application/cloudevents+json",
                            },
                            json={
                                "specversion": "1.0",
                                "id": "survivor-probe",
                                "source": "urn:ha:wake:" + scope["organization_id"],
                                "type": "test.native_ha.survivor",
                                "data": {"alive": True},
                            },
                        )
                        assert probe.status_code == 200, probe.text
                        assert probe.json()["status"] == "accepted"
                        timeline.append(
                            {
                                "phase": phase,
                                "gateway": origin,
                                "pid": processes[killed].pid,
                                "survivor_pid": processes[survivor].pid,
                                "elapsed_seconds": time.monotonic() - started,
                            }
                        )

                    for generation in (1, 2):

                        async def waiting():
                            await no_errors()
                            return await pool.fetchrow(
                                "SELECT r.id,s.job_id,s.session_id FROM marie_studio.hitl_request r JOIN marie_scheduler.job_suspension s ON s.id=(r.context_data->>'suspension_id')::uuid WHERE s.dag_id=%s AND r.status='pending' AND s.state='waiting' AND s.cleanup_confirmed_at IS NOT NULL",
                                dag,
                            )

                        review, current_job, current_session = await until(
                            waiting, timeout=70
                        )
                        session, job = session or current_session, job or current_job
                        assert session == current_session and job == current_job
                        await until(drained, timeout=30)
                        assert (
                            await pool.fetchval(
                                "SELECT count(*) FROM marie_scheduler.job WHERE state='active' OR (state='suspended' AND (run_owner IS NOT NULL OR run_attempt_id IS NOT NULL OR lease_owner IS NOT NULL OR run_lease_expires_at IS NOT NULL))"
                            )
                            == 0
                        )
                        timeline.append(
                            {
                                "phase": f"wait-{generation}",
                                "elapsed_seconds": time.monotonic() - started,
                                "live_vms": len(live),
                                "etcd_holders": await asyncio.to_thread(
                                    tickets.list_holders_all
                                ),
                            }
                        )
                        if generation == 1 and fault_phase == "during_wait":
                            origin = await pool.fetchval(
                                "SELECT gateway FROM public.ha_dispatch WHERE job_id=%s AND suspension_id IS NULL",
                                job,
                            )
                            await kill_gateway(origin, phase="wait-origin-sigkill")
                        elif generation == 2:
                            assert (
                                await pool.fetchval(
                                    "SELECT gateway FROM public.ha_dispatch WHERE job_id=%s AND suspension_id IS NOT NULL ORDER BY at DESC LIMIT 1",
                                    job,
                                )
                                == settings[survivor]["name"]
                            )
                        await studio_vote(
                            checkout,
                            environment,
                            str(review),
                            str(reviewer),
                            "approve",
                            scope["organization_id"],
                        )
                        if generation == 1 and fault_phase == "after_effect":

                            async def committed():
                                await no_errors()
                                return await pool.fetchval(
                                    "SELECT to_jsonb(b) FROM public.native_ha_barrier b WHERE job_id=%s",
                                    job,
                                )

                            barrier = await until(committed, timeout=60)
                            assert len(live) == 1 and supervisor.slots == set()
                            assert list(runs.iterdir())
                            holders = await asyncio.to_thread(tickets.list_holders_all)
                            holder = holders["agent_executor"][str(job)]
                            assert holder.run_attempt_id == barrier["attempt_id"]
                            assert (
                                await pool.fetchval(
                                    "SELECT count(*) FROM marie_scheduler.job_tool_effect WHERE id=%s AND run_attempt_id=%s",
                                    barrier["effect_id"],
                                    barrier["attempt_id"],
                                )
                                == 1
                            )
                            timeline.append(
                                {
                                    "phase": "effect-committed-guest-receipt-blocked",
                                    "live_vms": len(live),
                                    "attempt_id": barrier["attempt_id"],
                                    "effect_id": barrier["effect_id"],
                                    "etcd_tickets": sum(
                                        len(value) for value in holders.values()
                                    ),
                                }
                            )
                            await kill_gateway(
                                barrier["gateway"], phase="live-continuation-sigkill"
                            )

                            async def reaped():
                                return (
                                    not live
                                    and not list(runs.iterdir())
                                    and supervisor.slots == {0}
                                )

                            await until(reaped, timeout=10)
                            timeline.append(
                                {
                                    "phase": "killed-continuation-vm-reaped",
                                    "live_vms": len(live),
                                    "elapsed_seconds": time.monotonic() - started,
                                }
                            )

                    async def completed():
                        await no_errors()
                        return await pool.fetchval(
                            "SELECT count(*)=3 AND bool_and(state='completed') FROM marie_scheduler.job WHERE dag_id=%s",
                            dag,
                        )

                    await until(completed, timeout=70)
                    await until(drained)
                    retry_count = int(fault_phase == "after_effect")
                    assert len(launches) == len(set(launches)) == 3 + retry_count
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.job_attempt WHERE dag_id=%s",
                            dag,
                        )
                        == 5 + retry_count
                    )
                    assert (
                        await pool.fetchval(
                            "SELECT sum(retry_count) FROM marie_scheduler.job WHERE dag_id=%s",
                            dag,
                        )
                        == retry_count
                    )
                    assert (
                        await pool.fetchval(
                            "SELECT session_id FROM marie_scheduler.job WHERE id=%s",
                            job,
                        )
                        == session
                    )
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.job_tool_effect WHERE job_id=%s",
                            job,
                        )
                        == 2
                    )
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM public.ha_dispatch WHERE job_id=%s AND gateway=%s AND suspension_id IS NOT NULL",
                            job,
                            settings[survivor]["name"],
                        )
                        == 2
                    )
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM public.ha_dispatch WHERE endpoint='ha://child' AND gateway=%s",
                            settings[survivor]["name"],
                        )
                        == 1
                    )
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_studio.hitl_response"
                        )
                        == 2
                    )
                    assert not await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job WHERE run_lease_expires_at IS NOT NULL OR lease_expires_at IS NOT NULL"
                    )
                    assert not any(
                        (await asyncio.to_thread(tickets.read_count_all)).values()
                    )
                    recovered = await pool.fetch(
                        "SELECT run_attempt_id::text FROM marie_scheduler.job_attempt WHERE recovery_at IS NOT NULL"
                    )
                    assert recovered == ([(barrier["attempt_id"],)] if barrier else [])
                    if barrier:
                        assert (
                            await pool.fetchval(
                                "SELECT count(*) FROM marie_scheduler.job_tool_effect WHERE id=%s AND run_attempt_id=%s",
                                barrier["effect_id"],
                                barrier["attempt_id"],
                            )
                            == 1
                        )
                    report = dict(
                        fault_phase=fault_phase,
                        topology=topology,
                        timeline=timeline,
                        jobs=3,
                        attempts=5 + retry_count,
                        waits=2,
                        vms=3 + retry_count,
                        effects=2,
                        retries=retry_count,
                        recovered_attempts=recovered,
                        receipt_barrier=barrier,
                        final_etcd_holders=0,
                        final_vms=0,
                        elapsed_seconds=time.monotonic() - started,
                        dispatches=await pool.fetch(
                            "SELECT gateway,pid,suspension_id,endpoint FROM public.ha_dispatch ORDER BY at"
                        ),
                        http=await pool.fetch(
                            "SELECT gateway,path,status FROM public.ha_http"
                        ),
                        postgres_port=config["port"],
                        etcd_port=int(port),
                        namespace=namespace,
                        boundaries=__doc__,
                    )
                    destination = Path(
                        os.getenv(
                            "MARIE_NATIVE_HA_REPORT",
                            str(tmp_path / "native-ha-report.json"),
                        )
                    )
                    destination = destination.with_name(
                        f"{destination.stem}-{fault_phase}{destination.suffix}"
                    )
                    destination.write_text(json.dumps(report, indent=2, default=str))
                    print("NATIVE_HA " + json.dumps(report, default=str))
            except BaseException:
                print(
                    "NATIVE_HA_FAILURE "
                    + json.dumps(
                        {
                            "errors": await pool.fetch(
                                "SELECT * FROM public.ha_errors"
                            ),
                            "states": await pool.fetch(
                                "SELECT state::text,count(*) FROM marie_scheduler.job GROUP BY 1"
                            ),
                            "processes": [(p.pid, p.exitcode) for p in processes],
                            "logs": str(tmp_path),
                        },
                        default=str,
                    )
                )
                raise
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                for process in processes:
                    await asyncio.to_thread(process.join, 8)
                    if process.is_alive():
                        process.kill()
                        await asyncio.to_thread(process.join, 3)
                stop.set()
                await asyncio.to_thread(supervisor_thread.join, 2)
                for thread in handlers:
                    await asyncio.to_thread(thread.join, 5)
                await pool.close()
                await asyncio.to_thread(etcd.delete_prefix, "")
                etcd.close()
