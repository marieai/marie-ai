"""Real KVM, scheduler, CloudEvents and Studio HTTP qualification.

Gateway submission/distribution are called in process. JobManager storage and
etcd tickets are fixtures; the worker endpoint, node supervisor, fresh VMs,
native snapshots, database authorization and signed Studio votes are real.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import socket
import threading
import time
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.events.routing import EventRouter
from marie.events.targets import SchedulerTargetDispatcher
from marie.job.common import JobInfo, JobStatus
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from psycopg.rows import tuple_row
from tests.events.runtime_identity import seed_runtime_key
from tests.integration.scheduler._queue_consumer_harness import owned_database
from tests.integration.scheduler.test_gateway_suspension_stress import (
    Tickets,
    WorkerBoundary,
    eventually,
)
from tests.unit.serve.runtimes.gateway.test_marie_gateway_submission import (
    build_gateway,
)

from deploy.firecracker.runner import FirecrackerRunner
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.organization_paths import organization_root
from marie.query_planner import mapper
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    Query,
    QueryPlan,
    QueryPlanRegistry,
)
from marie.scheduler import planner_util, psql
from marie.scheduler.repository import JobRepository
from tests.fixtures.agent_traces import agent_traces as agent_traces
from tests.integration.agent.firecracker.invoice_sandbox import (
    forward_invoice,
    invoice_executor,
    invoice_node,
)


class AgentTickets(Tickets):
    def validate_holder(self, executor, job, *, owner, run_attempt_id):
        return owner == job and self.renew(executor, job, run_attempt_id=run_attempt_id)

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
        try:
            return await forward_invoice(self.worker, self.pool, self.tickets, request)
        except RuntimeError:
            if self.shared.pop('lost_receipt', False):
                raise InjectedReceiptLoss from None
            raise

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
            except RuntimeError:
                if not self.shared.get("expect_rejection"):
                    raise
                reason = await self.pool.fetchval(
                    "SELECT data#>>'{metadata,agent_composition_run,stopReason}' FROM marie_scheduler.job WHERE id=%s",
                    job,
                )
                assert reason == "rejected"
                await self.publish(
                    job, info, JobStatus.FAILED, {"error": "Member start rejected"}
                )
                await self.event_publisher.join()
                self.tickets.release(
                    "agent_executor", job, run_attempt_id=info.run_attempt_id
                )
                self.shared["rejected"] = True
                return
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
            if not isinstance(outcome, dict):
                (answer,) = outcome
                assert answer.text == (
                    "Parent received canary passed"
                    if self.shared["specialist"]
                    else "canary passed"
                )
                outcome = {"job_output": {"text": answer.text}}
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
    checkout: Path,
    environment: dict,
    review: str,
    reviewer: str,
    decision: str,
    organization_id: str,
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
        organization_id,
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


async def saved_review_agent(pool, checkout, root, org, agent, review_all, gate=False):
    from tests.integration.agent.test_repository_tool_grants import install_tool_catalog

    await pool.execute("CREATE SCHEMA marie_studio")
    await install_tool_catalog(pool, checkout / "packages/@marie/db/prisma/migrations")
    # Model and rollout gates have their own qualification. Use the real tool catalog.
    await pool.execute("""
        CREATE FUNCTION marie_runtime.agent_composition_enabled(uuid,text,text)
            RETURNS boolean LANGUAGE SQL AS 'SELECT true';
        CREATE FUNCTION marie_runtime.agent_composition_timeout(text)
            RETURNS int LANGUAGE SQL AS 'SELECT 60';
        CREATE FUNCTION marie_runtime.single_agent_package_enabled(uuid,text)
            RETURNS boolean LANGUAGE SQL AS 'SELECT true';
        CREATE FUNCTION marie_runtime.agent_package_model_allowed(text,text,jsonb,text)
            RETURNS boolean LANGUAGE SQL AS 'SELECT true';
    """)
    tool = await pool.fetchval(
        "SELECT tool_id FROM marie_studio.agent_package_tool_bindings WHERE binding='get_node_defaults'"
    )
    definition = dict(
        organizationId=str(org),
        agentId=str(agent),
        name="Review lookup",
        kind="single",
        output="text",
        modelId="deployment-model",
        role="Planner",
        goal="Check the defaults.",
        reviewAllTools=review_all,
        tools=[]
        if gate
        else [dict(toolId=str(tool), enabled=True, requireApproval=not review_all)],
    )
    return await save_package(pool, checkout, root, org, agent, definition)


async def save_package(pool, checkout, root, org, agent, definition):
    source = root / "definition.json"
    source.write_text(json.dumps(definition))
    output = root / "package"
    api = checkout / "packages/api"
    process = await asyncio.create_subprocess_exec(
        str(api / "node_modules/.bin/tsx"),
        "scripts/render-agent-package.ts",
        "--build",
        str(source),
        str(output),
        cwd=api,
    )
    assert await process.wait() == 0
    digest = hashlib.sha256((output / "manifest.json").read_bytes()).hexdigest()
    folder = organization_root(org, root) / ".agent-packages" / str(agent)
    folder.mkdir(parents=True)
    output.rename(folder / digest)
    await pool.execute(
        "INSERT INTO marie_studio.agent_definitions (id,purpose,visibility,organization_id,package_definition,package_digest) "
        "VALUES (%s,'agent','organization',%s,%s::jsonb,%s)",
        agent,
        org,
        json.dumps(definition),
        digest,
    )
    return digest


def probe_approval(monkeypatch, pool, calls):
    from marie.executor.agent.repository_activity import ToolActivity
    from marie.executor.agent.sandbox_worker import AttemptWorker

    dispatch = AttemptWorker._dispatch_repository_tool

    async def exercise(worker, item, call_id, tool_id, arguments, *, activity):
        async def attempt(args):
            return await dispatch(
                worker,
                item,
                call_id,
                tool_id,
                args,
                activity=ToolActivity(item, activity.review),
            )

        with pytest.raises(PermissionError, match="exact approved proposal"):
            await attempt({"method": "NOOP"})
        await pool.execute(
            "UPDATE marie_studio.tool_definitions SET is_enabled=false WHERE id=%s",
            tool_id,
        )
        with pytest.raises(PermissionError, match="unavailable"):
            await attempt(arguments)
        await pool.execute(
            "UPDATE marie_studio.tool_definitions SET is_enabled=true WHERE id=%s",
            tool_id,
        )
        assert not calls
        result = await dispatch(
            worker, item, call_id, tool_id, arguments, activity=activity
        )
        # A fresh local activity cannot bypass the database consumption marker.
        with pytest.raises(PermissionError, match="already consumed"):
            await attempt(arguments)
        return result

    monkeypatch.setattr(AttemptWorker, "_dispatch_repository_tool", exercise)


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    ("decisions", "lose_receipt", "repository"),
    [
        (("approve", "approve"), False, False),
        (("reject", "approve"), False, False),
        (("approve", "approve"), True, False),
        pytest.param(("approve",), False, True, id="repository-approve"),
        pytest.param(("reject",), False, True, id="repository-reject"),
        pytest.param(("reject", "approve"), False, True, id="repository-change"),
        pytest.param(("cancel",), False, True, id="repository-cancel"),
        pytest.param(("approve", "approve"), False, "graph", id="graph-revise"),
        pytest.param(("approve",), False, "graph", id="graph-approve"),
        pytest.param(("reject",), False, "graph", id="graph-reject"),
        pytest.param(("cancel",), False, "graph", id="graph-cancel"),
        pytest.param(("approve",), False, "swarm", id="swarm-approve"),
        pytest.param(("approve",), False, "specialist", id="specialist-approve"),
        pytest.param(("cancel",), False, "specialist", id="specialist-cancel"),
    ],
)
async def test_gateway_agent_native_multicycle_review(
    monkeypatch, tmp_path, decisions, lose_receipt, repository, agent_traces
):
    specialist = repository == "specialist"
    gate = repository == "graph"
    gate_visits = []
    revise = gate and len(decisions) > 1
    composed = gate or repository == "swarm"
    child = specialist or composed
    member, occurrence = uuid4(), uuid4()
    assets = os.environ.get("MARIE_SANDBOX_TEST_KVM")
    checkout = os.environ.get("MARIE_STUDIO_TEST_CHECKOUT")
    if not assets or not checkout:
        pytest.skip("Set MARIE_SANDBOX_TEST_KVM and MARIE_STUDIO_TEST_CHECKOUT")
    from reportlab.pdfgen.canvas import Canvas

    assets, checkout = Path(assets), Path(checkout)
    started = time.monotonic()
    shared = dict(
        infos={},
        errors=[],
        dispatches=[],
        specialist=specialist,
        expect_rejection=gate and decisions[0] == "reject",
    )
    lost_effects = []
    from marie_workflow_examples.invoice import notes

    publish = notes.publish_note

    async def lose_first_receipt(*args, **kwargs):
        result = await publish(*args, **kwargs)
        if lose_receipt and not lost_effects:
            lost_effects.append(result['effect_id'])
            shared['lost_receipt'] = True
            raise InjectedReceiptLoss(
                'Lost acknowledgement after invoice effect commit'
            )
        return result

    monkeypatch.setattr(notes, 'publish_note', lose_first_receipt)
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
                        params=operation if role == "agent" else {},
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
    agent = uuid4()
    calls = []
    if repository:
        from marie.executor.agent import sandbox_worker

        handler = sandbox_worker.call_repository_tool

        def counted(name, arguments):
            calls.append((name, arguments))
            return handler(name, arguments)

        monkeypatch.setattr(sandbox_worker, "call_repository_tool", counted)
        monkeypatch.setenv("MARIE_AGENT_PACKAGE_ROOT", str(tmp_path))
        scenario = "change" if len(decisions) > 1 else decisions[0]
        operation = dict(
            task="graph canary"
            if gate
            else "delegate canary private parent review canary"
            if specialist
            else f"library canary {scenario} review canary",
            workload="repository-agent",
            agent_id=str(agent),
        )
    else:
        operation = dict(
            task="Review both proposed invoice notes.",
            workload="invoice",
            model="invoice-test",
            document_id="invoice-17",
            document_revision=1,
            input_path="invoice.pdf",
            input_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        )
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
        await conn.execute(
            files("marie_workflow_examples.invoice").joinpath("notes.sql").read_text()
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
        monkeypatch.setenv("MARIE_TEST_INVOICE_DATABASE", dsn)
        org = uuid4()
        await pool.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES(%s,'Native',%s,%s)",
            org,
            str(org),
            uuid4(),
        )
        with psycopg.connect(dsn) as studio:
            _, _, reviewer = seed_runtime_key(studio, org)
        if repository:
            digest = await saved_review_agent(
                pool,
                checkout,
                tmp_path,
                org,
                member if child else agent,
                decisions[0] == "reject",
                gate,
            )
            if child:
                key = str(occurrence)
                composition = (
                    dict(
                        kind="graph",
                        inputs=[key],
                        result=key,
                        edges=[],
                        nodes=[dict(id=key, join="all", review=True, x=0, y=0)],
                    )
                    if gate
                    else dict(
                        kind="swarm",
                        entry=key,
                        maxTransfers=0,
                        maxTurns=1,
                        timeout=20,
                        memberTimeout=15,
                        window=0,
                        minUnique=0,
                    )
                )
                members = [
                    dict(
                        id=key,
                        agentId=str(member),
                        name="Reader",
                        description="revision canary"
                        if revise
                        else "Look up receiving records",
                        toolIds=[],
                    )
                ]
                if revise:
                    judge, verdict, final = uuid4(), str(uuid4()), str(uuid4())
                    await save_package(
                        pool,
                        checkout,
                        tmp_path,
                        org,
                        judge,
                        dict(
                            organizationId=str(org),
                            agentId=str(judge),
                            name="Verdict",
                            kind="single",
                            modelId="structured-canary",
                            role="Reviewer",
                            goal="Check draft",
                            modelSettings=dict(reasoningEffort="low", verbosity="high"),
                            output=dict(
                                name="ReceiptCount",
                                schema=dict(
                                    type="object",
                                    required=["count", "status"],
                                    properties=dict(
                                        count=dict(type="integer"),
                                        status=dict(
                                            type=["string", "null"],
                                            enum=["ready", None],
                                        ),
                                    ),
                                    additionalProperties=False,
                                ),
                            ),
                        ),
                    )
                    members.extend(
                        [
                            dict(
                                id=verdict,
                                agentId=str(judge),
                                name="Judge",
                                description="revision canary",
                                toolIds=[],
                            ),
                            dict(
                                id=final,
                                agentId=str(member),
                                name="Publish",
                                description="publish canary",
                                toolIds=[],
                            ),
                        ]
                    )
                    composition["result"] = final
                    composition["nodes"].extend(
                        [dict(id=k, x=1, y=0, join="all") for k in (verdict, final)]
                    )
                    composition["edges"] = [
                        {"from": key, "to": verdict},
                        {
                            "from": verdict,
                            "to": key,
                            "when": {"field": "count", "equals": 1},
                            "maxReturns": 1,
                        },
                        {
                            "from": verdict,
                            "to": final,
                            "when": {"field": "count", "equals": 2},
                        },
                    ]
                await save_package(
                    pool,
                    checkout,
                    tmp_path,
                    org,
                    agent,
                    dict(
                        organizationId=str(org),
                        agentId=str(agent),
                        name="Reviewer",
                        kind="single",
                        output="text",
                        modelId="deployment-model",
                        role="Parent",
                        goal="private parent",
                        **({"composition": composition} if composed else {}),
                        members=members,
                    ),
                )
            if scenario == "approve":
                probe_approval(monkeypatch, pool, calls)
                environment["MARIE_TEST_REVIEW_ROLLBACK"] = "1"
        path = tmp_path / 'control'
        supervisor = invoice_node(
            pool, assets, tmp_path, 'native-test', launch, monkeypatch
        )

        def new_worker():
            return invoice_executor(
                assets,
                tmp_path,
                path,
                'native-test',
                'MARIE_TEST_INVOICE_DATABASE',
                repository=bool(repository),
            )

        worker = new_worker()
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
                scope = dict(organization_id=str(org))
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
                            op_params=operation,
                        ),
                    )
                )
                assert response.parameters["status"] == "ok", response.parameters
                dag = response.parameters["job_id"]
                session = None
                for cycle, decision in enumerate(decisions):

                    async def waiting():
                        return await pool.fetchrow(
                            "SELECT r.id,s.session_id FROM marie_runtime.hitl_request r JOIN marie_scheduler.job_suspension s ON s.id=(r.context_data->>'suspension_id')::uuid WHERE s.job_id=%s AND r.status='pending' AND s.state='waiting' AND s.cleanup_confirmed_at IS NOT NULL",
                            ids[1],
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
                    await worker._isolated_execution.aclose()
                    if repository:
                        assert calls == []
                        proposal, interrupt, has_deadline = await pool.fetchrow(
                            """SELECT r.request_payload,s.interrupt,r.timeout_at=s.expires_at
                               FROM marie_runtime.hitl_request r JOIN marie_scheduler.job_suspension s
                                 ON s.id=(r.context_data->>'suspension_id')::uuid WHERE r.id=%s""",
                            review,
                        )
                        assert has_deadline
                        assert interrupt["package_digest"] == digest and interrupt[
                            "member_path"
                        ] == ([str(occurrence)] if child else [])
                        if child:
                            assert proposal["specialist"] == "Reader"
                            assert proposal["agent_id"] == str(member)
                            assert proposal["visit_id"] == interrupt["visit_id"]
                            assert proposal["member_path"] == [str(occurrence)]
                        if gate:
                            assert proposal["member_start"] and len(launches) == cycle
                            assert proposal["visit_id"] not in gate_visits
                            gate_visits.append(proposal["visit_id"])
                        assert proposal["tool"] == (
                            "start_member" if gate else "get_node_defaults"
                        )
                        method = "NOOP" if cycle else "BRANCH"
                        assert proposal["arguments"] == (
                            {} if gate else {"method": method}
                        )
                        encoded = json.dumps(
                            proposal["arguments"], separators=(",", ":")
                        ).encode()
                        assert (
                            proposal["arguments_sha256"]
                            == hashlib.sha256(encoded).hexdigest()
                        )
                        assert proposal["job_id"] == ids[1]
                        monkeypatch.setenv("MARIE_AGENT_TOOL_REVIEW_ENABLED", "false")
                        if not cycle:
                            from marie.scheduler.repository_agents import (
                                bind_repository_agent,
                            )

                            with pytest.raises(
                                ValueError, match="requiring tool review are disabled"
                            ):
                                await bind_repository_agent(
                                    pool,
                                    scope,
                                    {"on": "agent_executor://agent/execute"},
                                    dict(operation),
                                    agent_turn=False,
                                    fabric_group_id="native",
                                )
                        # Advance the current Save pointer while keeping the admitted files.
                        await pool.execute(
                            "UPDATE marie_studio.agent_definitions SET package_digest=repeat('f',64) WHERE id=%s",
                            member if child else agent,
                        )
                    await studio_vote(
                        checkout,
                        environment,
                        str(review),
                        str(reviewer),
                        decision,
                        str(org),
                    )
                    assert not live and list(runs.iterdir()) == []
                    if repository and decision == "cancel":
                        assert not calls and len(launches) == int(not gate)
                        assert (
                            await pool.fetchval(
                                "SELECT status::text FROM marie_runtime.hitl_request WHERE id=%s",
                                review,
                            )
                            == "cancelled"
                        )
                        assert (
                            await pool.fetchval(
                                "SELECT state FROM marie_scheduler.job_suspension WHERE job_id=%s",
                                ids[1],
                            )
                            == "cancelled"
                        )
                        return
                    assert (
                        await pool.fetchval(
                            "SELECT state::text FROM marie_scheduler.job WHERE id=%s",
                            ids[1],
                        )
                        == "suspended"
                    )
                    manager.worker = worker = new_worker()
                    await scheduler.start()
                    router = EventRouter(pool, dispatch, poll_seconds=0.02)
                    router_task = asyncio.create_task(router.run())

                if shared["expect_rejection"]:

                    async def rejected():
                        return shared.get("rejected") and not tickets.holders

                    await eventually(rejected, shared)
                    assert not calls and not launches and not live
                    assert not any(
                        s.name == "agent.member"
                        for s in agent_traces.get_finished_spans()
                    )
                    assert not await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job_suspension WHERE job_id=%s AND interrupt ? 'dispatch_attempt'",
                        ids[1],
                    )
                    return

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
                assert (
                    len(launches)
                    == len(set(launches))
                    == int(not gate) + len(decisions) + int(lose_receipt)
                )
                assert len(shared["dispatches"]) == 3 + len(decisions) + int(
                    lose_receipt
                )
                assert await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.job_attempt WHERE dag_id=%s",
                    dag,
                ) == 3 + len(decisions) + int(lose_receipt)
                assert await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.job_attempt WHERE dag_id=%s AND attempt_state='suspended'",
                    dag,
                ) == len(decisions)
                if composed:
                    visits = [
                        s
                        for s in agent_traces.get_finished_spans()
                        if s.name == 'agent.member'
                    ]
                    assert len(visits) == (5 if revise else 1 if gate else 2)
                    assert {
                        s.attributes['marie.visit_id']
                        for s in visits
                        if s.attributes['marie.specialist'] == 'Reader'
                    } == set(gate_visits or [proposal['visit_id']])
                    summary = await pool.fetchval(
                        "SELECT data#>'{metadata,agent_composition_run}' FROM marie_scheduler.job WHERE id=%s",
                        ids[1],
                    )
                    assert (
                        summary['stopReason'] == 'completed'
                        and len(summary['visits']) == (5 if revise else 1)
                        and summary['transfers'] == 0
                    )
                if specialist:
                    spans = agent_traces.get_finished_spans()
                    visits = [s for s in spans if s.name == 'agent.specialist']
                    assert len(visits) == 2
                    assert {s.attributes['marie.visit_id'] for s in visits} == {
                        proposal['visit_id']
                    }
                    assert (
                        len({s.attributes['marie.run_attempt_id'] for s in visits}) == 2
                    )
                    assert (
                        sum(
                            e.name == 'agent.tool.call' for s in spans for e in s.events
                        )
                        == 1
                    )
                if repository:
                    assert calls == [("get_node_defaults", {"method": method})] * (
                        0 if gate else decisions.count("approve")
                    )
                    assert await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job_suspension WHERE job_id=%s AND interrupt ? 'dispatch_attempt'",
                        ids[1],
                    ) == decisions.count("approve")
                else:
                    assert await pool.fetchval(
                        "SELECT count(*) FROM marie_workflow_examples.invoice_note WHERE job_id=%s",
                        ids[1],
                    ) == decisions.count("approve")
                assert len(lost_effects) == int(lose_receipt)
                if lost_effects:
                    assert (
                        await pool.fetchval(
                            "SELECT count(*) FROM marie_workflow_examples.invoice_note WHERE id=%s AND job_id=%s",
                            lost_effects[0],
                            ids[1],
                        )
                        == 1
                    )
                assert await pool.fetchval(
                    "SELECT count(*) FROM marie_runtime.hitl_response"
                ) == len(decisions)
                assert await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.review.completed.v1'"
                ) == len(decisions)
                assert not live and list(runs.iterdir()) == []
                print(
                    "NATIVE_SUSPENSION "
                    + json.dumps(
                        dict(
                            decisions=decisions,
                            vms=len(launches),
                            attempts=len(shared["dispatches"]),
                            waits=len(decisions),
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
                await worker._isolated_execution.aclose()
                stop.set()
                await asyncio.to_thread(node.join, 2)
                for thread in threads:
                    await asyncio.to_thread(thread.join, 2)
                await pool.close()
