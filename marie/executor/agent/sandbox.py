"""Run one scheduler-owned task using a deployment-selected Box adapter."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from typing import assert_never
from uuid import UUID, uuid4

from deploy.marie_sandbox.protocol import WORKLOAD_NAME, bounded_text
from marie.executor.agent.box_runtime import (
    AgentCoreRuntime,
    BoxRuntime,
    SelfHostedRuntime,
)
from marie.executor.agent.config import AgentCoreBox, SandboxConfig, SelfHostedBox
from marie.scheduler.agent_attempt import authorize_attempt
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


class SandboxExecution:
    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        self.pool = AsyncPostgresConnectionPool()
        self.pool_lock = asyncio.Lock()
        self.node = str(uuid4())
        runtime = config.runtime
        self.runtime: BoxRuntime
        if isinstance(runtime, SelfHostedBox):
            self.runtime = SelfHostedRuntime(runtime)
        elif isinstance(runtime, AgentCoreBox):
            self.runtime = AgentCoreRuntime(runtime, config.timeout_seconds)
        else:
            assert_never(runtime)

    async def aclose(self) -> None:
        await self.pool.close()

    async def execute(
        self, task: str, system_message: str, parameters: dict, *, submitted_task: str
    ) -> str:
        workload = parameters['payload']['op_params'].get('workload', 'default')
        if not isinstance(workload, str) or not WORKLOAD_NAME.fullmatch(workload):
            raise ValueError('Invalid Box workload')
        job, attempt, owner = (
            parameters.get(k) for k in ('job_id', 'run_attempt_id', 'run_owner')
        )
        if (
            not all(isinstance(v, str) and v.strip() for v in (job, attempt, owner))
            or parameters.get('node_task_id', job) != job
        ):
            raise ValueError(
                'Box execution requires a scheduled job, run owner and attempt'
            )
        UUID(job)
        session_id = str(UUID(attempt))
        payload = json.dumps(
            {
                'workload': workload,
                'task': bounded_text(task),
                'system_message': bounded_text(system_message),
            },
            ensure_ascii=False,
        ).encode()
        digest = hashlib.sha256(submitted_task.encode()).hexdigest()
        profile = self.config.runtime.model_dump_json() + '/' + workload

        async def authorize(claim: bool) -> None:
            if not await authorize_attempt(
                self.pool,
                self.config.schema_name,
                job,
                attempt,
                owner,
                task_digest=digest,
                node=self.node,
                profile=profile,
                claim=claim,
                workload=workload,
            ):
                raise ValueError('Unowned or spent Box execution attempt')

        async with asyncio.timeout(self.config.timeout_seconds):
            async with self.pool_lock:
                await self.pool.initialize_dsn(os.environ[self.config.database_dsn_env])
            await authorize(claim=True)
            turn = asyncio.create_task(self.runtime.invoke(session_id, payload))
            try:
                while not turn.done():
                    await asyncio.wait((turn,), timeout=1)
                    await authorize(claim=False)
                return turn.result()
            finally:
                turn.cancel()
                await asyncio.gather(turn, return_exceptions=True)
