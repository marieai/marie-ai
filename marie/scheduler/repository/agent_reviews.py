"""PostgreSQL transitions for the isolated invoice queue.

Every workflow mutation locks tenant and document authority, the DAG, the job,
its active attempt and its review in order. Database wall time is sampled after
these locks are held. No transaction spans a guest, reviewer or storage call.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)

LIVE = {"created", "active", "waiting_review", "resume_ready"}
PROFILE = "durable_invoice_review"
SLOT = "invoice-note"
RECEIPT_FIELDS = (
    "receipt_id",
    "job_id",
    "review_id",
    "generation",
    "tool_use_id",
    "proposal_digest",
    "destination",
    "note",
)


class ReviewNotFound(LookupError):
    """The resource does not exist or is outside the caller's scope."""


class ReviewConflict(RuntimeError):
    """The requested transition no longer matches durable state."""


@dataclass
class _Locked:
    conn: AsyncPostgresConnection
    tenant: dict
    document: dict
    workflow: dict
    job: dict
    dag: dict
    review: dict
    now: datetime

    @property
    def revoked(self) -> bool:
        return (
            not self.tenant["enabled"]
            or not self.document["enabled"]
            or self.tenant["epoch"] != self.workflow["tenant_epoch"]
            or self.document["epoch"] != self.workflow["document_epoch"]
        )

    def fresh(self, max_lag: timedelta) -> bool:
        return all(
            timedelta() <= self.now - row["synced_at"] <= max_lag
            for row in (self.tenant, self.document)
        )

    def check_workflow(self, lag: timedelta) -> None:
        if self.revoked or not self.fresh(lag):
            raise ReviewNotFound()
        if (
            self.workflow["cancel_requested_at"]
            or self.dag["state"] not in ("active", "created")
            or self.now >= self.workflow["workflow_deadline"]
        ):
            raise ReviewConflict("workflow closed")

    def check_attempt(self, attempt_id: str, node_id: str) -> None:
        if (
            self.job["state"] != "active"
            or str(self.job["run_attempt_id"]) != str(attempt_id)
            or self.job["run_owner"] != node_id
            or self.job["run_lease_expires_at"] <= self.now
        ):
            raise ReviewConflict("inactive execution claim")


class AgentReviewRepository:
    def __init__(
        self,
        pool: AsyncPostgresConnectionPool,
        schema: str = "marie_scheduler",
        *,
        max_grant_lag_seconds: int = 300,
        cleanup_timeout_seconds: int = 60,
    ) -> None:
        if (
            not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", schema)
            or min(max_grant_lag_seconds, cleanup_timeout_seconds) <= 0
        ):
            raise ValueError("invalid repository configuration")
        self.pool = pool
        self.schema = schema
        self.lag = timedelta(seconds=max_grant_lag_seconds)
        self.cleanup_timeout = timedelta(seconds=cleanup_timeout_seconds)

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[AsyncPostgresConnection]:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SET LOCAL marie.invoice_transition = 'on'")
                yield conn

    async def _row(
        self,
        conn: AsyncPostgresConnection,
        table: str,
        fields: Sequence[str],
        condition: str,
        *args: Any,
        lock: bool = False,
    ) -> dict:
        row = await conn.fetchrow(
            f"SELECT {','.join(fields)} FROM {self.schema}.{table} "
            f"WHERE {condition}" + (" FOR UPDATE" if lock else ""),
            *args,
        )
        if row is None:
            return {}
        return (
            dict(row)
            if isinstance(row, Mapping)
            else dict(zip(fields, row, strict=True))
        )

    async def _authority(
        self, conn: AsyncPostgresConnection, tenant_id: str, document_id: str
    ) -> tuple[dict, dict]:
        tenant = await self._row(
            conn,
            "invoice_tenant_grant",
            (
                "enabled",
                "epoch",
                "synced_at",
                "max_parked",
                "max_stored_bytes",
                "max_model_tokens",
                "charged_tokens",
            ),
            "tenant_id=%s",
            tenant_id,
            lock=True,
        )
        doc = await self._row(
            conn,
            "invoice_document_grant",
            ("enabled", "epoch", "synced_at"),
            "tenant_id=%s AND document_id=%s",
            tenant_id,
            document_id,
            lock=True,
        )
        if not tenant or not doc:
            raise ReviewNotFound()
        return tenant, doc

    @asynccontextmanager
    async def _locked(
        self,
        key: str,
        *,
        by_review: bool = False,
        reviewer: tuple[str, str] | None = None,
    ) -> AsyncIterator[_Locked]:
        async with self._transaction() as conn:
            condition = "job_id=%s"
            if by_review:
                condition = f"job_id=(SELECT job_id FROM {self.schema}.invoice_review WHERE review_id=%s)"
            w = await self._row(
                conn,
                "invoice_workflow",
                (
                    "job_id",
                    "dag_id",
                    "consumer_job_id",
                    "tenant_id",
                    "document_id",
                    "tenant_epoch",
                    "document_epoch",
                    "input_version",
                    "input_digest",
                    "input_bytes",
                    "image_digest",
                    "workflow_deadline",
                    "cancel_requested_at",
                    "replacements",
                    "disposition",
                ),
                condition,
                key,
            )
            if not w:
                raise ReviewNotFound()
            tenant, doc = await self._authority(conn, w["tenant_id"], w["document_id"])
            grant = {}
            if reviewer:
                grant = await self._row(
                    conn,
                    "invoice_reviewer_grant",
                    ("enabled", "synced_at"),
                    "tenant_id=%s AND document_id=%s AND issuer=%s AND subject=%s",
                    w["tenant_id"],
                    w["document_id"],
                    *reviewer,
                    lock=True,
                )
            dag = await self._row(
                conn, "dag", ("state",), "id=%s", w["dag_id"], lock=True
            )
            job = await self._row(
                conn,
                "job",
                (
                    "id",
                    "name",
                    "state",
                    "run_attempt_id",
                    "run_owner",
                    "run_lease_expires_at",
                ),
                "id=%s",
                w["job_id"],
                lock=True,
            )
            if not job or not dag:
                raise ReviewNotFound()
            await self._row(
                conn, "job", ("id",), "id=%s", w["consumer_job_id"], lock=True
            )
            w.update(
                await self._row(
                    conn,
                    "invoice_workflow",
                    ("cancel_requested_at", "replacements", "disposition"),
                    "job_id=%s",
                    w["job_id"],
                    lock=True,
                )
            )
            if job["run_attempt_id"]:
                await self._row(
                    conn,
                    "job_attempt",
                    ("run_attempt_id",),
                    "run_attempt_id=%s",
                    job["run_attempt_id"],
                    lock=True,
                )
            review = await self._row(
                conn,
                "invoice_review",
                (
                    "review_id",
                    "generation",
                    "origin_attempt",
                    "origin_node",
                    "checkpoint_digest",
                    "interrupt_id",
                    "tool_use_id",
                    "proposal_digest",
                    "note",
                    "destination",
                    "expires_at",
                    "decision",
                    "issuer",
                    "subject",
                    "idempotency_key",
                    "decided_at",
                    "consumed_at",
                ),
                "job_id=%s",
                w["job_id"],
                lock=True,
            )
            if review:
                await self._row(
                    conn,
                    "invoice_receipt",
                    ("receipt_id",),
                    "review_id=%s",
                    review["review_id"],
                    lock=True,
                )
            now = await conn.fetchval("SELECT clock_timestamp()")
            locked = _Locked(conn, tenant, doc, w, job, dag, review, now)
            if reviewer and (
                not grant
                or not grant["enabled"]
                or not tenant["enabled"]
                or not doc["enabled"]
                or not locked.fresh(self.lag)
                or not timedelta() <= now - grant["synced_at"] <= self.lag
            ):
                raise ReviewNotFound()
            yield locked

    async def create_workflow(
        self,
        *,
        tenant_id: str,
        document_id: str,
        input_version: str,
        input_digest: str,
        image_digest: str,
        workflow_deadline: datetime,
        input_bytes: int,
        queue: str,
        dag_id: str | None = None,
        job_id: str | None = None,
        consumer_job_id: str | None = None,
        serialized_dag: dict | None = None,
    ) -> dict:
        """Atomically publish the verified input binding and both scheduled jobs."""
        if (
            not all((tenant_id, document_id, input_version, image_digest, queue))
            or input_bytes <= 0
        ):
            raise ValueError("missing admission binding")
        dag_id, job_id, consumer_job_id = (
            str(value or uuid4()) for value in (dag_id, job_id, consumer_job_id)
        )
        async with self._transaction() as c:
            t, d = await self._authority(c, tenant_id, document_id)
            now = await c.fetchval("SELECT clock_timestamp()")
            if not all(
                x["enabled"] and timedelta() <= now - x["synced_at"] <= self.lag
                for x in (t, d)
            ):
                raise ReviewNotFound()
            if workflow_deadline - now < timedelta(hours=12):
                raise ReviewConflict("insufficient overnight review window")
            if (
                input_bytes + await self._stored_bytes(c, tenant_id)
                > t["max_stored_bytes"]
            ):
                raise ReviewConflict("tenant storage budget exhausted")
            await c.execute(
                f"""INSERT INTO {self.schema}.dag
                (id,name,state,planner,submission_name,project_id,serialized_dag,hard_sla,task_count)
                VALUES (%s,'invoice_tool_review','active','invoice_tool_review',%s,%s,%s,%s,2)""",
                dag_id,
                queue,
                tenant_id,
                Jsonb(serialized_dag or {}),
                workflow_deadline,
            )
            for level, (jid, endpoint, deps) in enumerate(
                (
                    (job_id, "invoice-review", []),
                    (consumer_job_id, "consume-invoice-review", [job_id]),
                )
            ):
                await c.execute(
                    f"""INSERT INTO {self.schema}.job
                    (id,dag_id,name,policy,retry_limit,data,dependencies,job_level,hard_sla,keep_until)
                    VALUES (%s,%s,%s,%s,0,%s,%s,%s,%s,GREATEST(%s,now()+interval '14 days'))""",
                    jid,
                    dag_id,
                    queue,
                    PROFILE,
                    Jsonb(
                        {
                            "metadata": {
                                "on": f"firecracker_agent_executor://agent/{endpoint}"
                            }
                        }
                    ),
                    Jsonb(deps),
                    level,
                    workflow_deadline,
                    workflow_deadline,
                )
            await c.execute(
                f"""INSERT INTO {self.schema}.invoice_workflow
                (job_id,dag_id,consumer_job_id,tenant_id,document_id,tenant_epoch,document_epoch,
                 input_version,input_digest,input_bytes,image_digest,workflow_deadline)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                job_id,
                dag_id,
                consumer_job_id,
                tenant_id,
                document_id,
                t["epoch"],
                d["epoch"],
                input_version,
                input_digest,
                input_bytes,
                image_digest,
                workflow_deadline,
            )
        return dict(dag_id=dag_id, job_id=job_id, consumer_job_id=consumer_job_id)

    async def _stored_bytes(self, c: AsyncPostgresConnection, tenant: str) -> int:
        return int(
            await c.fetchval(
                f"""SELECT COALESCE(sum(w.input_bytes+COALESCE(octet_length(r.checkpoint),0)),0)
            FROM {self.schema}.invoice_workflow w LEFT JOIN {self.schema}.invoice_review r USING(job_id)
            WHERE w.tenant_id=%s""",
                tenant,
            )
        )

    async def storage_namespace(self) -> str:
        namespace = await self.pool.fetchval(
            f"SELECT namespace_id FROM {self.schema}.invoice_storage_namespace WHERE singleton"
        )
        if namespace is None:
            raise RuntimeError("invoice storage namespace missing")
        return str(namespace)

    async def referenced_input(
        self, tenant_id: str, input_version: str, input_digest: str
    ) -> bool:
        return await self.pool.fetchval(
            f"""SELECT EXISTS(SELECT FROM {self.schema}.invoice_workflow
            WHERE tenant_id=%s AND input_version=%s AND input_digest=%s)""",
            tenant_id,
            input_version,
            input_digest,
        )

    async def ready_jobs(
        self,
        queue: str,
        limit: int,
        *,
        tenant_id: str | None = None,
        checkpoint_key_ids: list[str] | None = None,
        image_digest: str | None = None,
    ) -> list[str]:
        return await self.pool.fetchval(
            f"""SELECT COALESCE(jsonb_agg(id),'[]'::jsonb) FROM (
            SELECT j.id FROM {self.schema}.job j JOIN {self.schema}.invoice_workflow w ON w.job_id=j.id
            WHERE j.name=%s AND (%s::text IS NULL OR w.tenant_id=%s) AND j.state IN ('created','resume_ready') AND w.workflow_deadline>clock_timestamp()
            AND (%s::text IS NULL OR w.image_digest=%s)
            AND (j.state='created' OR %s::text[] IS NULL OR EXISTS (
                SELECT FROM {self.schema}.invoice_review r WHERE r.job_id=j.id
                AND encode(substring(r.checkpoint FROM 1 FOR 8),'hex')=ANY(%s::text[])))
            AND w.cancel_requested_at IS NULL AND NOT EXISTS (SELECT FROM {self.schema}.invoice_cleanup c
                WHERE c.job_id=j.id AND c.acknowledged_at IS NULL AND c.quarantined_at IS NULL)
            ORDER BY j.created_on,j.id LIMIT %s) ready""",
            queue,
            tenant_id,
            tenant_id,
            image_digest,
            image_digest,
            checkpoint_key_ids,
            checkpoint_key_ids,
            limit,
        )

    async def claim(
        self,
        job_id: str,
        *,
        queue: str,
        node_id: str,
        image_digest: str,
        tenant_id: str | None = None,
        checkpoint_key_ids: list[str] | None = None,
    ) -> dict:
        async with self._locked(job_id) as x:
            x.check_workflow(self.lag)
            if tenant_id is not None and tenant_id != x.workflow["tenant_id"]:
                raise ReviewNotFound()
            if (
                not node_id
                or x.job["state"] not in ("created", "resume_ready")
                or x.job["name"] != queue
                or x.workflow["image_digest"] != image_digest
            ):
                raise ReviewConflict("ineligible execution")
            if await x.conn.fetchval(
                f"""SELECT EXISTS(SELECT FROM {self.schema}.invoice_cleanup
                WHERE acknowledged_at IS NULL AND ((job_id=%s AND quarantined_at IS NULL) OR node_id=%s))""",
                job_id,
                node_id,
            ):
                raise ReviewConflict("cleanup outstanding")
            checkpoint = (
                await x.conn.fetchval(
                    f"SELECT checkpoint FROM {self.schema}.invoice_review WHERE job_id=%s",
                    job_id,
                )
                if x.review
                else None
            )
            if x.job["state"] == "resume_ready" and (
                not checkpoint
                or checkpoint_key_ids is not None
                and bytes(checkpoint[:8]).hex() not in checkpoint_key_ids
            ):
                raise ReviewConflict("incompatible checkpoint key")
            attempt_id = str(uuid4())
            deadline = min(
                x.now + timedelta(minutes=5), x.workflow["workflow_deadline"]
            )
            await x.conn.execute(
                f"""UPDATE {self.schema}.job SET state='active', run_attempt_id=%s,run_owner=%s,
                run_lease_expires_at=%s,started_on=COALESCE(started_on,%s) WHERE id=%s""",
                attempt_id,
                node_id,
                deadline,
                x.now,
                job_id,
            )
            await x.conn.execute(
                f"""INSERT INTO {self.schema}.job_attempt(run_attempt_id,job_id,job_name,dag_id,
                run_owner,scheduler_lease_owner,executor) VALUES (%s,%s,%s,%s,%s,%s,'firecracker_agent_executor')""",
                attempt_id,
                job_id,
                queue,
                x.workflow["dag_id"],
                node_id,
                node_id,
            )
            result = {
                k: str(v) if isinstance(v, UUID) else v for k, v in x.workflow.items()
            }
            for k in (
                "review_id",
                "generation",
                "decision",
                "interrupt_id",
                "tool_use_id",
                "proposal_digest",
                "note",
                "destination",
                "checkpoint_digest",
            ):
                v = x.review.get(k)
                result[k] = str(v) if isinstance(v, UUID) else v
            current_time = await x.conn.fetchval("SELECT clock_timestamp()")
            remaining = (deadline - current_time).total_seconds()
            if remaining <= 0:
                raise ReviewConflict("execution deadline passed during claim")
            return {
                **result,
                "attempt_id": attempt_id,
                "node_id": node_id,
                "segment_deadline": deadline,
                "segment_seconds_remaining": min(300.0, remaining),
                "checkpoint": checkpoint,
            }

    async def validate_attempt(
        self,
        job_id: str,
        attempt_id: str,
        node_id: str,
        *,
        image_digest: str | None = None,
    ) -> bool:
        # The supervisor polls during short write transactions. A consistent
        # committed snapshot is sufficient here; publication rechecks under lock.
        return await self.pool.fetchval(
            f"""SELECT EXISTS(SELECT FROM {self.schema}.invoice_workflow w
            JOIN {self.schema}.job j ON j.id=w.job_id AND j.dag_id=w.dag_id
            JOIN {self.schema}.dag dag ON dag.id=w.dag_id
            JOIN {self.schema}.job_attempt a ON a.run_attempt_id=j.run_attempt_id AND a.job_id=j.id
            JOIN {self.schema}.invoice_tenant_grant t ON t.tenant_id=w.tenant_id
            JOIN {self.schema}.invoice_document_grant d ON (d.tenant_id,d.document_id)=(w.tenant_id,w.document_id)
            WHERE w.job_id=%s AND j.state='active' AND j.run_attempt_id=%s AND j.run_owner=%s
              AND a.terminal_at IS NULL AND a.run_owner=j.run_owner AND dag.state IN ('active','created')
              AND w.cancel_requested_at IS NULL AND (%s::text IS NULL OR w.image_digest=%s)
              AND w.workflow_deadline>statement_timestamp() AND j.run_lease_expires_at>statement_timestamp()
              AND t.enabled AND d.enabled AND t.epoch=w.tenant_epoch AND d.epoch=w.document_epoch
              AND t.synced_at BETWEEN statement_timestamp()-%s AND statement_timestamp()
              AND d.synced_at BETWEEN statement_timestamp()-%s AND statement_timestamp())""",
            job_id,
            attempt_id,
            node_id,
            image_digest,
            image_digest,
            self.lag,
            self.lag,
        )

    async def cleanup_requested(
        self, job_id: str, attempt_id: str, node_id: str
    ) -> bool:
        return await self.pool.fetchval(
            f"""SELECT EXISTS(SELECT FROM {self.schema}.invoice_cleanup
           WHERE job_id=%s AND attempt_id=%s AND node_id=%s AND acknowledged_at IS NULL)""",
            job_id,
            attempt_id,
            node_id,
        )

    async def reserve_model_tokens(
        self, job_id: str, attempt_id: str, node_id: str, tokens: int
    ) -> None:
        async with self._locked(job_id) as x:
            x.check_workflow(self.lag)
            x.check_attempt(attempt_id, node_id)
            if (
                tokens <= 0
                or x.tenant["charged_tokens"] + tokens > x.tenant["max_model_tokens"]
            ):
                raise ReviewConflict("tenant model budget exceeded")
            await x.conn.execute(
                f"UPDATE {self.schema}.invoice_tenant_grant SET charged_tokens=charged_tokens+%s WHERE tenant_id=%s",
                tokens,
                x.workflow["tenant_id"],
            )

    async def _close(
        self, x: _Locked, state: str, reason: str, *, disposition: str | None = None
    ) -> None:
        c = x.conn
        jid = x.job["id"]
        attempt = x.job["run_attempt_id"]
        if attempt:
            await c.execute(
                f"""INSERT INTO {self.schema}.invoice_cleanup(attempt_id,job_id,node_id)
                VALUES (%s,%s,%s) ON CONFLICT DO NOTHING""",
                attempt,
                jid,
                x.job["run_owner"],
            )
            await c.execute(
                f"""UPDATE {self.schema}.job_attempt SET terminal_at=%s,terminal_work_state=%s,
                terminal_status=%s,attempt_state=%s,terminal_accepted=true,terminal_source='invoice_scheduler',
                recovery_at=%s,recovery_state=%s,recovery_reason=%s,updated_on=%s WHERE run_attempt_id=%s AND terminal_at IS NULL""",
                x.now,
                state,
                reason,
                reason,
                x.now if reason == "worker_lost" else None,
                state if reason == "worker_lost" else None,
                "INVOICE_EXECUTION_LOST" if reason == "worker_lost" else None,
                x.now,
                attempt,
            )
        await c.execute(
            f"""UPDATE {self.schema}.job SET state=%s,completed_on=%s,output=%s,
            lease_owner=NULL,lease_expires_at=NULL,run_owner=NULL,run_attempt_id=NULL,run_lease_expires_at=NULL
            WHERE id=%s""",
            state,
            None if state in LIVE else x.now,
            Jsonb({"disposition": disposition}) if disposition else None,
            jid,
        )
        if disposition:
            await c.execute(
                f"UPDATE {self.schema}.invoice_workflow SET disposition=%s WHERE job_id=%s",
                disposition,
                jid,
            )
        if state in ("expired", "cancelled", "failed"):
            await c.execute(
                f"UPDATE {self.schema}.job SET state='cancelled',completed_on=%s WHERE id=%s AND state='created'",
                x.now,
                x.workflow["consumer_job_id"],
            )
            await c.execute(
                f"UPDATE {self.schema}.dag SET state=%s,completed_on=%s WHERE id=%s",
                state,
                x.now,
                x.workflow["dag_id"],
            )

    async def suspend(
        self,
        job_id: str,
        attempt_id: str,
        node_id: str,
        *,
        checkpoint: bytes,
        checkpoint_digest: str,
        note: str,
        proposal_digest: str,
        destination: str,
        tool_use_id: str,
        interrupt_id: str,
    ) -> str:
        async with self._locked(job_id) as x:
            if x.revoked or not x.fresh(self.lag):
                raise ReviewNotFound()
            if (
                not checkpoint
                or len(checkpoint) > 4194304
                or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_digest)
            ):
                raise ReviewConflict("invalid checkpoint")
            if x.review:
                if (
                    str(x.review["origin_attempt"]) == str(attempt_id)
                    and x.review["origin_node"] == node_id
                    and all(
                        x.review[k] == v
                        for k, v in dict(
                            checkpoint_digest=checkpoint_digest,
                            note=note,
                            proposal_digest=proposal_digest,
                            destination=destination,
                            tool_use_id=tool_use_id,
                            interrupt_id=interrupt_id,
                        ).items()
                    )
                ):
                    return str(x.review["review_id"])
                raise ReviewConflict("suspension conflicts with frozen proposal")
            x.check_workflow(self.lag)
            x.check_attempt(attempt_id, node_id)
            if (
                not note.strip()
                or len(note.encode()) > 8192
                or destination != SLOT
                or not tool_use_id
                or not interrupt_id
                or not re.fullmatch(r"[0-9a-f]{64}", proposal_digest)
            ):
                raise ReviewConflict("invalid proposal")
            tenant = x.workflow["tenant_id"]
            count = await x.conn.fetchval(
                f"""SELECT count(*) FROM {self.schema}.invoice_workflow w
                JOIN {self.schema}.job j ON j.id=w.job_id WHERE w.tenant_id=%s AND j.state='waiting_review'""",
                tenant,
            )
            if (
                count >= x.tenant["max_parked"]
                or len(checkpoint) + await self._stored_bytes(x.conn, tenant)
                > x.tenant["max_stored_bytes"]
            ):
                raise ReviewConflict("tenant review budget exhausted")
            rid = await x.conn.fetchval(
                f"""INSERT INTO {self.schema}.invoice_review(job_id,origin_attempt,origin_node,
                checkpoint,checkpoint_digest,note,proposal_digest,destination,tool_use_id,interrupt_id,expires_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING review_id""",
                job_id,
                attempt_id,
                node_id,
                checkpoint,
                checkpoint_digest,
                note,
                proposal_digest,
                destination,
                tool_use_id,
                interrupt_id,
                min(x.now + timedelta(hours=48), x.workflow["workflow_deadline"]),
            )
            await self._close(x, "waiting_review", "suspended")
            return str(rid)

    async def _receipt(self, x: _Locked) -> dict:
        row = await self._row(
            x.conn,
            "invoice_receipt",
            RECEIPT_FIELDS,
            "job_id=%s AND tenant_id=%s AND dag_id=%s AND destination=%s",
            x.job["id"],
            x.workflow["tenant_id"],
            x.workflow["dag_id"],
            SLOT,
            lock=True,
        )
        return {k: str(v) if isinstance(v, UUID) else v for k, v in row.items()}

    async def _dto(self, x: _Locked) -> dict:
        return {
            **{
                k: x.workflow[k]
                for k in ("tenant_id", "document_id", "input_version", "input_digest")
            },
            **{
                k: x.review[k]
                for k in (
                    "note",
                    "destination",
                    "expires_at",
                    "proposal_digest",
                    "decision",
                    "decided_at",
                )
            },
            "review_id": str(x.review["review_id"]),
            "receipt": (await self._receipt(x)) or None,
            "agent_text": await x.conn.fetchval(
                f"SELECT agent_text FROM {self.schema}.invoice_workflow WHERE job_id=%s",
                x.job["id"],
            ),
        }

    async def get_review(self, review_id: str, *, issuer: str, subject: str) -> dict:
        async with self._locked(
            review_id, by_review=True, reviewer=(issuer, subject)
        ) as x:
            return await self._dto(x)

    async def decide(
        self,
        review_id: str,
        *,
        issuer: str,
        subject: str,
        decision: str,
        proposal_digest: str,
        idempotency_key: str,
    ) -> dict:
        async with self._locked(
            review_id, by_review=True, reviewer=(issuer, subject)
        ) as x:
            r = x.review
            if (
                decision not in ("approve", "deny")
                or not 0 < len(idempotency_key) <= 256
                or r["proposal_digest"] != proposal_digest
            ):
                raise ReviewConflict("decision does not match proposal")
            if r["decision"]:
                if (decision, issuer, subject, idempotency_key) != (
                    r["decision"],
                    r["issuer"],
                    r["subject"],
                    r["idempotency_key"],
                ):
                    raise ReviewConflict("decision already recorded")
            else:
                x.check_workflow(self.lag)
                if x.job["state"] != "waiting_review" or x.now >= r["expires_at"]:
                    raise ReviewConflict("review closed")
                await x.conn.execute(
                    f"""UPDATE {self.schema}.invoice_review SET decision=%s,issuer=%s,subject=%s,
                    idempotency_key=%s,decided_at=%s WHERE review_id=%s""",
                    decision,
                    issuer,
                    subject,
                    idempotency_key,
                    x.now,
                    review_id,
                )
                await self._close(
                    x,
                    "resume_ready",
                    "decided",
                    disposition="denied" if decision == "deny" else None,
                )
                r.update(decision=decision, decided_at=x.now)
            return await self._dto(x)

    @staticmethod
    def _matching_receipt(x: _Locked, receipt: dict) -> bool:
        return bool(
            receipt
            and x.review.get("decision") == "approve"
            and x.review["consumed_at"]
            and receipt["review_id"] == str(x.review["review_id"])
            and all(
                receipt[k] == x.review[k]
                for k in (
                    "generation",
                    "proposal_digest",
                    "tool_use_id",
                    "note",
                    "destination",
                )
            )
        )

    async def publish(
        self,
        job_id: str,
        attempt_id: str,
        node_id: str,
        *,
        proposal_digest: str,
        tool_use_id: str,
        note: str,
    ) -> dict:
        async with self._locked(job_id) as x:
            x.check_workflow(self.lag)
            x.check_attempt(attempt_id, node_id)
            r = x.review
            if r.get("decision") != "approve" or (
                proposal_digest,
                tool_use_id,
                note,
            ) != (r["proposal_digest"], r["tool_use_id"], r["note"]):
                raise ReviewConflict("tool call has no matching approval")
            receipt = await self._receipt(x)
            if receipt:
                if not self._matching_receipt(x, receipt):
                    raise ReviewConflict("receipt identity mismatch")
                return receipt
            if r["consumed_at"]:
                raise ReviewConflict("consumed approval without receipt")
            await x.conn.execute(
                f"""INSERT INTO {self.schema}.invoice_receipt(tenant_id,dag_id,job_id,
                review_id,generation,proposal_digest,tool_use_id,destination,note) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                x.workflow["tenant_id"],
                x.workflow["dag_id"],
                job_id,
                r["review_id"],
                r["generation"],
                r["proposal_digest"],
                r["tool_use_id"],
                r["destination"],
                r["note"],
            )
            await x.conn.execute(
                f"UPDATE {self.schema}.invoice_review SET consumed_at=%s WHERE review_id=%s",
                x.now,
                r["review_id"],
            )
            return await self._receipt(x)

    async def finish(
        self,
        job_id: str,
        attempt_id: str,
        node_id: str,
        *,
        policy_failure: bool = False,
        agent_text: str | None = None,
    ) -> str:
        async with self._locked(job_id) as x:
            x.check_workflow(self.lag)
            x.check_attempt(attempt_id, node_id)
            receipt = await self._receipt(x)
            if x.review.get("decision") == "deny" and not receipt:
                disposition = "denied"
            elif not policy_failure and not x.review and not receipt:
                disposition = "no_tool"
            elif not policy_failure and self._matching_receipt(x, receipt):
                disposition = "published"
            else:
                await self._close(x, "failed", "policy_failure")
                return "failed"
            await self._close(x, "completed", "completed", disposition=disposition)
            if agent_text is not None:
                encoded = (
                    agent_text[:8192]
                    .replace("\x00", "�")
                    .encode("utf-8", errors="replace")
                )
                text = encoded[:8192].decode("utf-8", errors="ignore")
                await x.conn.execute(
                    f"UPDATE {self.schema}.invoice_workflow SET agent_text=%s WHERE job_id=%s",
                    text,
                    job_id,
                )
            return disposition

    async def _lost(self, x: _Locked) -> str:
        if x.review.get("decision") == "deny":
            await self._close(x, "completed", "worker_lost", disposition="denied")
            return "completed"
        if x.review.get("decision") == "approve" and x.workflow["replacements"] == 0:
            await x.conn.execute(
                f"UPDATE {self.schema}.invoice_workflow SET replacements=1 WHERE job_id=%s",
                x.job["id"],
            )
            await self._close(x, "resume_ready", "worker_lost")
            return "resume_ready"
        await self._close(x, "failed", "worker_lost")
        return "failed"

    async def fail(self, job_id: str, attempt_id: str, node_id: str) -> str:
        async with self._locked(job_id) as x:
            x.check_workflow(self.lag)
            x.check_attempt(attempt_id, node_id)
            return await self._lost(x)

    async def pending_cleanup(self, node_id: str) -> list[dict]:
        return await self.pool.fetchval(
            f"""SELECT COALESCE(jsonb_agg(jsonb_build_object('job_id',job_id,
            'attempt_id',attempt_id,'node_id',node_id,'quarantined',quarantined_at IS NOT NULL)
            ORDER BY requested_at),'[]'::jsonb) FROM {self.schema}.invoice_cleanup
            WHERE node_id=%s AND acknowledged_at IS NULL""",
            node_id,
        )

    async def acknowledge_cleanup(self, attempt_id: str, node_id: str) -> bool:
        acknowledged = await self.pool.fetchval(
            f"""UPDATE {self.schema}.invoice_cleanup
            SET acknowledged_at=COALESCE(acknowledged_at,clock_timestamp())
            WHERE attempt_id=%s AND node_id=%s RETURNING true""",
            attempt_id,
            node_id,
        )
        return bool(acknowledged)

    async def due_jobs(
        self, queue: str, limit: int, *, tenant_id: str | None = None
    ) -> list[str]:
        return await self.pool.fetchval(
            f"""SELECT COALESCE(jsonb_agg(id),'[]'::jsonb) FROM (
            SELECT j.id FROM {self.schema}.invoice_workflow w JOIN {self.schema}.job j ON j.id=w.job_id
            JOIN {self.schema}.job child ON child.id=w.consumer_job_id
            JOIN {self.schema}.dag dag ON dag.id=w.dag_id
            JOIN {self.schema}.invoice_tenant_grant t ON t.tenant_id=w.tenant_id
            JOIN {self.schema}.invoice_document_grant d ON (d.tenant_id,d.document_id)=(w.tenant_id,w.document_id)
            LEFT JOIN {self.schema}.invoice_review r ON r.job_id=j.id WHERE j.name=%s AND (%s::text IS NULL OR w.tenant_id=%s) AND (
              ((j.state IN ('created','active','waiting_review','resume_ready') OR
                (j.state='completed' AND child.state='created')) AND
                (w.workflow_deadline<=clock_timestamp() OR w.cancel_requested_at IS NOT NULL OR
                 dag.state NOT IN ('active','created') OR NOT t.enabled OR NOT d.enabled OR
                 w.tenant_epoch<>t.epoch OR w.document_epoch<>d.epoch OR
                 (j.state='waiting_review' AND r.expires_at<=clock_timestamp()) OR
                 (j.state='active' AND j.run_lease_expires_at<=clock_timestamp()))) OR
              EXISTS(SELECT FROM {self.schema}.invoice_cleanup c WHERE c.job_id=j.id AND c.acknowledged_at IS NULL
                AND c.quarantined_at IS NULL AND c.requested_at + %s <= clock_timestamp()))
            ORDER BY j.created_on,j.id LIMIT %s) due""",
            queue,
            tenant_id,
            tenant_id,
            self.cleanup_timeout,
            limit,
        )

    async def reconcile(self, job_id: str) -> str:
        async with self._locked(job_id) as x:
            await x.conn.execute(
                f"""UPDATE {self.schema}.invoice_cleanup SET quarantined_at=%s
                WHERE job_id=%s AND quarantined_at IS NULL AND acknowledged_at IS NULL
                AND requested_at+%s<=%s""",
                x.now,
                job_id,
                self.cleanup_timeout,
                x.now,
            )
            state = x.job["state"]
            if state not in LIVE and not (
                state == "completed" and x.dag["state"] == "active"
            ):
                return state
            if (
                x.revoked
                or x.workflow["cancel_requested_at"]
                or x.dag["state"] not in ("active", "created")
            ):
                return await self._cancel(x, "cancelled")
            if (
                x.now >= x.workflow["workflow_deadline"]
                or state == "waiting_review"
                and x.now >= x.review["expires_at"]
            ):
                return await self._cancel(x, "expired")
            if state == "active" and x.now >= x.job["run_lease_expires_at"]:
                return await self._lost(x)
            return state

    async def _cancel(self, x: _Locked, state: str) -> str:
        if x.job["state"] not in LIVE:
            # An upstream result may already be final while its dependent is queued.
            if x.job["state"] == "completed" and x.dag["state"] == "active":
                await x.conn.execute(
                    f"UPDATE {self.schema}.job SET state='cancelled',completed_on=%s WHERE id=%s AND state='created'",
                    x.now,
                    x.workflow["consumer_job_id"],
                )
                await x.conn.execute(
                    f"UPDATE {self.schema}.dag SET state=%s,completed_on=%s WHERE id=%s",
                    state,
                    x.now,
                    x.workflow["dag_id"],
                )
            else:
                return x.job["state"]
        else:
            await self._close(x, state, state)
        await x.conn.execute(
            f"""UPDATE {self.schema}.invoice_workflow SET cancel_requested_at=COALESCE(cancel_requested_at,%s)
            WHERE job_id=%s""",
            x.now,
            x.job["id"],
        )
        return state

    async def operator_status(self, job_id: str, *, tenant_id: str) -> dict:
        async with self._locked(job_id) as x:
            w = x.workflow
            if tenant_id != w["tenant_id"]:
                raise ReviewNotFound()
            child_state = await x.conn.fetchval(
                f"SELECT state::text FROM {self.schema}.job WHERE id=%s",
                w["consumer_job_id"],
            )
            return {
                "job_id": str(w["job_id"]),
                "dag_id": str(w["dag_id"]),
                "consumer_job_id": str(w["consumer_job_id"]),
                "state": x.job["state"],
                "dag_state": x.dag["state"],
                "child_state": child_state,
                "review_id": str(x.review["review_id"]) if x.review else None,
                "disposition": w["disposition"],
            }

    async def cancel(self, job_id: str, *, tenant_id: str | None = None) -> str:
        async with self._locked(job_id) as x:
            if tenant_id is not None and tenant_id != x.workflow["tenant_id"]:
                raise ReviewNotFound()
            return await self._cancel(x, "cancelled")

    async def cancel_dag(self, dag_id: str) -> str:
        job_id = await self.pool.fetchval(
            f"SELECT job_id FROM {self.schema}.invoice_workflow WHERE dag_id=%s", dag_id
        )
        if not job_id:
            raise ReviewNotFound()
        return await self.cancel(str(job_id))

    async def pending_consumptions(
        self, queue: str, limit: int, *, tenant_id: str | None = None
    ) -> list[dict]:
        return await self.pool.fetchval(
            f"""SELECT COALESCE(jsonb_agg(to_jsonb(p)),'[]'::jsonb) FROM (
            SELECT w.tenant_id,w.dag_id,w.job_id,w.consumer_job_id FROM {self.schema}.invoice_workflow w
            JOIN {self.schema}.job j ON j.id=w.job_id JOIN {self.schema}.job child ON child.id=w.consumer_job_id
            JOIN {self.schema}.dag dag ON dag.id=w.dag_id
            WHERE j.name=%s AND (%s::text IS NULL OR w.tenant_id=%s) AND child.name=j.name AND j.state='completed' AND child.state='created'
              AND dag.state='active' AND w.cancel_requested_at IS NULL AND w.workflow_deadline>clock_timestamp()
            ORDER BY j.completed_on,j.id LIMIT %s) p""",
            queue,
            tenant_id,
            tenant_id,
            limit,
        )

    async def consume_by_job(
        self, consumer_job_id: str, queue: str, tenant_id: str
    ) -> dict:
        job_id = await self.pool.fetchval(
            f"""SELECT w.job_id FROM {self.schema}.invoice_workflow w
            JOIN {self.schema}.job c ON c.id=w.consumer_job_id
            WHERE w.consumer_job_id=%s AND c.name=%s AND w.tenant_id=%s""",
            consumer_job_id,
            queue,
            tenant_id,
        )
        if not job_id:
            raise ReviewNotFound()
        dag = await self.pool.fetchval(
            f"SELECT dag_id FROM {self.schema}.invoice_workflow WHERE job_id=%s", job_id
        )
        return await self.consume(tenant_id, str(dag), str(job_id))

    async def consume(self, tenant_id: str, dag_id: str, job_id: str) -> dict:
        async with self._locked(job_id) as x:
            w = x.workflow
            if (
                tenant_id != w["tenant_id"]
                or str(w["dag_id"]) != str(dag_id)
                or x.revoked
                or not x.fresh(self.lag)
            ):
                raise ReviewNotFound()
            existing = await x.conn.fetchval(
                f"""SELECT result FROM {self.schema}.invoice_consumption
                WHERE tenant_id=%s AND dag_id=%s AND job_id=%s AND destination=%s""",
                tenant_id,
                dag_id,
                job_id,
                SLOT,
            )
            if existing:
                return existing
            x.check_workflow(self.lag)
            child = await self._row(
                x.conn,
                "job",
                ("state",),
                "id=%s AND dag_id=%s",
                w["consumer_job_id"],
                dag_id,
                lock=True,
            )
            if (
                x.job["state"] != "completed"
                or w["disposition"] is None
                or child.get("state") != "created"
            ):
                raise ReviewConflict("upstream disposition unavailable")
            receipt = await self._receipt(x)
            if w["disposition"] == "published" and not self._matching_receipt(
                x, receipt
            ):
                raise ReviewConflict("receipt does not match approved operation")
            if (
                w["disposition"] == "denied"
                and (x.review.get("decision") != "deny" or receipt)
                or w["disposition"] == "no_tool"
                and (x.review or receipt)
            ):
                raise ReviewConflict("invalid upstream disposition")
            result = {
                "disposition": w["disposition"],
                "receipt_id": receipt.get("receipt_id"),
                "note": receipt.get("note"),
                "destination": SLOT,
                "job_id": str(job_id),
                "dag_id": str(dag_id),
                "tenant_id": tenant_id,
            }
            await x.conn.execute(
                f"""INSERT INTO {self.schema}.invoice_consumption(tenant_id,dag_id,job_id,destination,result)
                VALUES (%s,%s,%s,%s,%s)""",
                tenant_id,
                dag_id,
                job_id,
                SLOT,
                Jsonb(result),
            )
            await x.conn.execute(
                f"UPDATE {self.schema}.job SET state='completed',completed_on=%s,output=%s WHERE id=%s",
                x.now,
                Jsonb(
                    {
                        "disposition": w["disposition"],
                        "receipt_id": receipt.get("receipt_id"),
                    }
                ),
                w["consumer_job_id"],
            )
            await x.conn.execute(f"SELECT {self.schema}.resolve_dag_state(%s)", dag_id)
            return result
