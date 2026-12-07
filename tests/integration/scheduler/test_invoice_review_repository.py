from __future__ import annotations

import asyncio
import hashlib
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from marie.scheduler.state import WorkState
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

SQL = Path(__file__).resolve().parents[3] / "config/psql/schema"
DIGEST = hashlib.sha256(b"fixture").hexdigest()
CIPHER_DIGEST = hashlib.sha256(b"encrypted").hexdigest()
REVIEWER = {"issuer": "test-issuer", "subject": "reviewer"}


def test_parked_review_states_are_live() -> None:
    for value in ("waiting_review", "resume_ready"):
        assert value in {state.value for state in WorkState}
        assert not WorkState(value).is_terminal()


@pytest_asyncio.fixture
async def lane():
    port = os.environ.get("MARIE_INVOICE_TEST_PORT")
    if not port:
        pytest.skip(
            "requires a disposable PostgreSQL database via MARIE_INVOICE_TEST_PORT"
        )
    from marie.scheduler.repository.agent_reviews import AgentReviewRepository

    pool = AsyncPostgresConnectionPool()
    await pool.initialize(
        dict(
            hostname="127.0.0.1",
            port=port,
            username="postgres",
            password="",
            database="postgres",
        ),
        autocommit=True,
    )
    schema = f"invoice_{uuid4().hex}"
    repo = AgentReviewRepository(pool, schema)
    try:
        for prefix in (
            "001_schema",
            "002_enums",
            "005_job",
            "007_dag",
            "017_job_dependencies",
            "019_create_constraints",
            "022_sync_job_dependencies",
            "065_job_attempt",
            "106_invoice",
            "107_invoice",
            "109_invoice",
            "110_invoice",
            "lease/001_lease",
            "lease/003_extend",
            "lease/013_resolve",
            "lease/016_hydrate",
            "lease/019_queue",
        ):
            (script,) = SQL.glob(prefix + "*.sql")
            await pool.execute(script.read_text().replace("{schema}", schema))
        await pool.execute(
            f"INSERT INTO {schema}.invoice_tenant_grant(tenant_id) VALUES ('tenant')"
        )
        await pool.execute(
            f"INSERT INTO {schema}.invoice_document_grant(tenant_id,document_id) VALUES ('tenant','doc')"
        )
        await pool.execute(
            f"INSERT INTO {schema}.invoice_reviewer_grant(tenant_id,document_id,issuer,subject) VALUES ('tenant','doc','test-issuer','reviewer')"
        )
        ids = await repo.create_workflow(
            tenant_id="tenant",
            document_id="doc",
            input_version="v1",
            input_bytes=123,
            input_digest=DIGEST,
            image_digest=DIGEST,
            queue="isolated",
            workflow_deadline=datetime.now(timezone.utc) + timedelta(days=3),
        )
        yield repo, pool, schema, ids
    finally:
        await pool.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        await pool.close()


async def parked(repo, ids):
    job = ids["job_id"]
    claim = await repo.claim(
        job, queue="isolated", image_digest=DIGEST, node_id="node-a"
    )
    assert 0 < claim["segment_seconds_remaining"] <= 300
    suspension = dict(
        checkpoint=b"encrypted",
        checkpoint_digest=CIPHER_DIGEST,
        note="Total $45",
        proposal_digest=DIGEST,
        destination="invoice-note",
        tool_use_id="tool-42",
        interrupt_id="opaque",
    )
    rid = await repo.suspend(job, claim["attempt_id"], "node-a", **suspension)
    assert rid == await repo.suspend(job, claim["attempt_id"], "node-a", **suspension)
    return rid, claim


@pytest.mark.asyncio
async def test_review_recovery_preserves_one_publication_and_consumption(lane) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewConflict, ReviewNotFound

    repo, pool, s, ids = lane
    j, dag = ids["job_id"], ids["dag_id"]
    assert await repo.ready_jobs("isolated", 10) == [j]
    assert await repo.ready_jobs("other", 10) == []
    assert not await pool.fetchval(f"SELECT {s}.lease_jobs_by_id(ARRAY[%s::uuid])", j)
    rid, origin = await parked(repo, ids)
    assert await pool.fetchval(f"SELECT {s}.resolve_dag_state(%s)", dag) == "active"
    with pytest.raises(ReviewNotFound):
        await repo.get_review(rid, issuer="test-issuer", subject="outsider")
    vote = dict(
        **REVIEWER, decision="approve", proposal_digest=DIGEST, idempotency_key="vote"
    )
    assert await repo.decide(rid, **vote) == await repo.decide(rid, **vote)
    with pytest.raises(ReviewConflict):
        await repo.decide(rid, **{**vote, "decision": "deny"})
    with pytest.raises(ReviewConflict):
        await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="node-b")
    await repo.acknowledge_cleanup(origin["attempt_id"], "node-a")
    b = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="node-b")
    assert b["checkpoint"] == b"encrypted" and b["decision"] == "approve"
    effect = dict(proposal_digest=DIGEST, tool_use_id="tool-42", note="Total $45")
    receipt = await repo.publish(j, b["attempt_id"], "node-b", **effect)
    with pytest.raises(ReviewConflict):
        await repo.publish(
            j, b["attempt_id"], "node-b", **{**effect, "note": "changed"}
        )
    assert await repo.fail(j, b["attempt_id"], "node-b") == "resume_ready"
    assert (
        await pool.fetchval(
            f"SELECT recovery_state FROM {s}.job_attempt WHERE run_attempt_id=%s",
            b["attempt_id"],
        )
        == "resume_ready"
    )
    await repo.acknowledge_cleanup(b["attempt_id"], "node-b")
    c = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="node-c")
    with pytest.raises(ReviewConflict):
        await repo.publish(j, b["attempt_id"], "node-b", **effect)
    assert await repo.publish(j, c["attempt_id"], "node-c", **effect) == receipt
    assert await repo.finish(j, c["attempt_id"], "node-c") == "published"
    assert await repo.pending_consumptions("isolated", 10) == [
        {
            "tenant_id": "tenant",
            "dag_id": dag,
            "job_id": j,
            "consumer_job_id": ids["consumer_job_id"],
        }
    ]
    results = await asyncio.gather(*(repo.consume("tenant", dag, j) for _ in range(2)))
    assert results[0] == results[1]
    assert results[0]["receipt_id"] == receipt["receipt_id"]
    public_output = await pool.fetchval(
        f"SELECT output FROM {s}.job WHERE id=%s", ids["consumer_job_id"]
    )
    assert public_output == {
        "disposition": "published",
        "receipt_id": receipt["receipt_id"],
    }

    assert (
        await pool.fetchval(f"SELECT state FROM {s}.dag WHERE id=%s", dag)
        == "completed"
    )
    assert await pool.fetchval(f"SELECT retry_count FROM {s}.job WHERE id=%s", j) == 0


@pytest.mark.asyncio
async def test_denial_lost_worker_completes_without_receipt(lane) -> None:
    repo, _, _, ids = lane
    rid, a = await parked(repo, ids)
    await repo.decide(
        rid, **REVIEWER, decision="deny", proposal_digest=DIGEST, idempotency_key="k"
    )
    await repo.acknowledge_cleanup(a["attempt_id"], "node-a")
    j = ids["job_id"]
    b = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="b")
    assert await repo.fail(j, b["attempt_id"], "b") == "completed"
    result = await repo.consume("tenant", ids["dag_id"], j)
    assert result["disposition"] == "denied" and result["receipt_id"] is None


@pytest.mark.asyncio
async def test_cancel_racing_publication_preserves_only_a_preceding_effect(
    lane,
) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewConflict
    from marie.scheduler.repository.plans import (
        cancel_pending_jobs_for_dag,
        resume_jobs,
    )

    repo, pool, s, ids = lane
    rid, a = await parked(repo, ids)
    j, dag = ids["job_id"], ids["dag_id"]
    await repo.decide(
        rid, **REVIEWER, decision="approve", proposal_digest=DIGEST, idempotency_key="k"
    )
    await repo.acknowledge_cleanup(a["attempt_id"], "node-a")
    b = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="b")
    effect = dict(proposal_digest=DIGEST, tool_use_id="tool-42", note="Total $45")
    vote, cancelled = await asyncio.gather(
        repo.publish(j, b["attempt_id"], "b", **effect),
        pool.fetchval(cancel_pending_jobs_for_dag(s, dag, {})),
        return_exceptions=True,
    )
    assert cancelled == 2
    receipt = (await repo.get_review(rid, **REVIEWER))["receipt"]
    assert (isinstance(vote, ReviewConflict) and receipt is None) or vote == receipt
    with pytest.raises(ReviewConflict):
        await repo.publish(j, b["attempt_id"], "b", **effect)
    assert not await pool.fetchval(resume_jobs(s, "isolated", [j]))
    assert await pool.fetchval(
        f"SELECT cancel_requested_at IS NOT NULL FROM {s}.invoice_workflow WHERE job_id=%s",
        j,
    )
    assert (
        await pool.fetchval(f"SELECT state FROM {s}.dag WHERE id=%s", dag)
        == "cancelled"
    )


@pytest.mark.asyncio
async def test_waiting_expiry_and_grant_epoch_survive_reauthorization(lane) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewNotFound

    repo, pool, s, ids = lane
    rid, a = await parked(repo, ids)
    await pool.execute(
        f"UPDATE {s}.invoice_reviewer_grant SET synced_at=now()-interval '1 hour'"
    )
    with pytest.raises(ReviewNotFound):
        await repo.get_review(rid, **REVIEWER)
    await pool.execute(f"UPDATE {s}.invoice_reviewer_grant SET synced_at=now()")
    await pool.execute(f"UPDATE {s}.invoice_document_grant SET enabled=false")
    await pool.execute(f"UPDATE {s}.invoice_document_grant SET enabled=true")
    with pytest.raises(ReviewNotFound):
        await repo.decide(
            rid,
            **REVIEWER,
            decision="approve",
            proposal_digest=DIGEST,
            idempotency_key="k",
        )
    assert await repo.due_jobs("isolated", 10, tenant_id="tenant") == [ids["job_id"]]
    assert await repo.reconcile(ids["job_id"]) == "cancelled"


@pytest.mark.asyncio
async def test_clock_rechecked_after_lock_and_quarantine_allows_replacement(
    lane,
) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewConflict

    repo, pool, s, ids = lane
    rid, a = await parked(repo, ids)
    await repo.decide(
        rid, **REVIEWER, decision="approve", proposal_digest=DIGEST, idempotency_key="k"
    )
    await pool.execute(
        f"UPDATE {s}.invoice_cleanup SET requested_at=now()-interval '2 minutes'"
    )
    j = ids["job_id"]
    await repo.reconcile(j)
    with pytest.raises(ReviewConflict):
        await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="node-a")
    b = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="b")
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SET LOCAL marie.invoice_transition='on'")
            await conn.execute(
                f"UPDATE {s}.job SET run_lease_expires_at=clock_timestamp()+interval '0.2 second' WHERE id=%s",
                j,
            )
            task = asyncio.create_task(
                repo.publish(
                    j,
                    b["attempt_id"],
                    "b",
                    proposal_digest=DIGEST,
                    tool_use_id="tool-42",
                    note="Total $45",
                )
            )
            await asyncio.sleep(0.3)
    with pytest.raises(ReviewConflict):
        await task
    assert (
        await pool.fetchval(
            f"SELECT count(*) FROM {s}.claim_expired_run_leases(NULL,10)"
        )
        == 0
    )
    assert await repo.reconcile(j) == "resume_ready"
    await repo.acknowledge_cleanup(b["attempt_id"], "b")
    c = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="c")
    assert await repo.fail(j, c["attempt_id"], "c") == "failed"


@pytest.mark.asyncio
async def test_stale_vote_and_budget_exhaustion_cannot_advance_work(lane) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewConflict

    repo, pool, s, ids = lane
    j = ids["job_id"]
    claim = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="node-a")
    await pool.execute(f"UPDATE {s}.invoice_tenant_grant SET max_model_tokens=10")
    await repo.reserve_model_tokens(j, claim["attempt_id"], "node-a", 10)
    with pytest.raises(ReviewConflict):
        await repo.reserve_model_tokens(j, claim["attempt_id"], "node-a", 1)
    assert await repo.finish(j, claim["attempt_id"], "node-a") == "no_tool"
    result = await repo.consume_by_job(ids["consumer_job_id"], "isolated", "tenant")
    assert result["disposition"] == "no_tool" and result["receipt_id"] is None


@pytest.mark.asyncio
async def test_tombstone_retained_while_teardown_unacknowledged(lane) -> None:
    repo, pool, s, ids = lane
    await pool.execute(
        (SQL / "108_invoice_retention.sql").read_text().replace("{schema}", s)
    )
    j, dag = ids["job_id"], ids["dag_id"]
    a = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="a")
    assert not await repo.validate_attempt(j, a["attempt_id"], "a", image_digest="old")
    assert await repo.cancel(j) == "cancelled"
    await pool.execute(
        f"UPDATE {s}.dag SET completed_on=now()-interval '1 day' WHERE id=%s", dag
    )
    assert (
        await pool.fetchval(f"SELECT dags_deleted FROM {s}.purge_dags_older_than(1)")
        == 0
    )
    await pool.execute(
        f"UPDATE {s}.job SET keep_until=now()-interval '1 day' WHERE dag_id=%s", dag
    )
    assert (
        await pool.fetchval(f"SELECT dags_deleted FROM {s}.purge_dags_older_than(1)")
        == 0
    )
    await pool.execute(
        f"UPDATE {s}.job SET keep_until=now()+interval '1 day' WHERE dag_id=%s", dag
    )
    assert await repo.acknowledge_cleanup(a["attempt_id"], "a")
    assert (
        await pool.fetchval(f"SELECT dags_deleted FROM {s}.purge_dags_older_than(1)")
        == 0
    )
    await pool.execute(
        f"UPDATE {s}.job SET keep_until=now()-interval '1 day' WHERE dag_id=%s", dag
    )
    assert (
        await pool.fetchval(f"SELECT dags_deleted FROM {s}.purge_dags_older_than(1)")
        == 1
    )


@pytest.mark.asyncio
async def test_operator_status_and_cancel_respect_tenant(lane) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewNotFound

    repo, _, _, ids = lane
    rid, _ = await parked(repo, ids)
    j = ids["job_id"]
    with pytest.raises(ReviewNotFound):
        await repo.operator_status(j, tenant_id="other")
    with pytest.raises(ReviewNotFound):
        await repo.cancel(j, tenant_id="other")
    status = await repo.operator_status(j, tenant_id="tenant")
    assert status == {
        **ids,
        "state": "waiting_review",
        "dag_state": "active",
        "child_state": "created",
        "review_id": rid,
        "disposition": None,
    }
    assert await repo.cancel(j, tenant_id="tenant") == "cancelled"


@pytest.mark.asyncio
async def test_authorized_audit_after_doc_regrant_preserves_original_decision(
    lane,
) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewNotFound

    repo, pool, s, ids = lane
    rid, _ = await parked(repo, ids)
    vote = dict(
        **REVIEWER, decision="approve", proposal_digest=DIGEST, idempotency_key="k"
    )
    await repo.decide(rid, **vote)
    await pool.execute(f"UPDATE {s}.invoice_document_grant SET enabled=false")
    with pytest.raises(ReviewNotFound):
        await repo.get_review(rid, **REVIEWER)
    assert await repo.reconcile(ids["job_id"]) == "cancelled"
    await pool.execute(f"UPDATE {s}.invoice_document_grant SET enabled=true")
    assert (await repo.get_review(rid, **REVIEWER))["decision"] == "approve"
    assert (await repo.decide(rid, **vote))["decision"] == "approve"


@pytest.mark.asyncio
async def test_competing_voters_and_late_decision(lane) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewConflict

    repo, pool, s, ids = lane
    rid, _ = await parked(repo, ids)
    await pool.execute(
        f"INSERT INTO {s}.invoice_reviewer_grant(tenant_id,document_id,issuer,subject) VALUES ('tenant','doc','test-issuer','second')"
    )
    outcomes = await asyncio.gather(
        *(
            repo.decide(
                rid,
                issuer="test-issuer",
                subject=subject,
                decision=decision,
                proposal_digest=DIGEST,
                idempotency_key="k",
            )
            for subject, decision in (("reviewer", "approve"), ("second", "deny"))
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(value, ReviewConflict) for value in outcomes) == 1
    await pool.execute(
        f"UPDATE {s}.invoice_review SET expires_at=now()-interval '1 second'"
    )
    assert await repo.reconcile(ids["job_id"]) == "resume_ready"


@pytest.mark.asyncio
async def test_late_decision_waiting_review_expires(lane) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewConflict

    repo, pool, s, ids = lane
    rid, _ = await parked(repo, ids)
    await pool.execute(
        f"UPDATE {s}.invoice_review SET expires_at=now()-interval '1 second'"
    )
    with pytest.raises(ReviewConflict):
        await repo.decide(
            rid,
            **REVIEWER,
            decision="approve",
            proposal_digest=DIGEST,
            idempotency_key="k",
        )
    assert await repo.reconcile(ids["job_id"]) == "expired"


@pytest.mark.asyncio
async def test_liveness_does_not_wait_for_tenant_write_lock(lane) -> None:
    repo, pool, s, ids = lane
    j = ids["job_id"]
    a = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="a")
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                f"SELECT tenant_id FROM {s}.invoice_tenant_grant FOR UPDATE"
            )
            assert await asyncio.wait_for(
                repo.validate_attempt(j, a["attempt_id"], "a", image_digest=DIGEST),
                timeout=1,
            )
    assert not await repo.cleanup_requested(j, a["attempt_id"], "a")
    await repo.cancel(j)
    assert await repo.cleanup_requested(j, a["attempt_id"], "a")
    assert not await repo.validate_attempt(j, a["attempt_id"], "a", image_digest=DIGEST)


@pytest.mark.asyncio
async def test_checkpoint_key_rotation_keeps_incompatible_workers_out(lane) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewConflict

    repo, _, _, ids = lane
    j = ids["job_id"]
    rid, a = await parked(repo, ids)
    await repo.decide(
        rid, **REVIEWER, decision="approve", proposal_digest=DIGEST, idempotency_key="k"
    )
    await repo.acknowledge_cleanup(a["attempt_id"], "node-a")
    assert await repo.ready_jobs("isolated", 10, checkpoint_key_ids=[]) == []
    with pytest.raises(ReviewConflict):
        await repo.claim(
            j,
            queue="isolated",
            image_digest=DIGEST,
            node_id="different",
            checkpoint_key_ids=[],
        )
    correct = [b"encrypted"[:8].hex()]
    assert await repo.ready_jobs("isolated", 10, checkpoint_key_ids=correct) == [j]
    assert (
        await repo.claim(
            j,
            queue="isolated",
            image_digest=DIGEST,
            node_id="next",
            checkpoint_key_ids=correct,
        )
    )["checkpoint"] == b"encrypted"


@pytest.mark.asyncio
async def test_input_namespace_persists_on_schema_reinstall(lane) -> None:
    repo, pool, s, _ = lane
    first = await repo.storage_namespace()
    assert str(UUID(first)) == first
    await pool.execute(
        (SQL / "109_invoice_storage_namespace.sql").read_text().replace("{schema}", s)
    )
    assert await repo.storage_namespace() == first


@pytest.mark.asyncio
async def test_ready_discovery_filters_runner_profile_before_limit(lane) -> None:
    repo, _, _, ids = lane
    second = await repo.create_workflow(
        tenant_id="tenant",
        document_id="doc",
        input_version="second",
        input_digest=DIGEST,
        input_bytes=100,
        image_digest="next-profile",
        queue="isolated",
        workflow_deadline=datetime.now(timezone.utc) + timedelta(days=3),
    )
    assert await repo.ready_jobs("isolated", 1, image_digest="next-profile") == [
        second["job_id"]
    ]
    assert await repo.ready_jobs("isolated", 1, image_digest=DIGEST) == [ids["job_id"]]


@pytest.mark.asyncio
async def test_authorized_denial_keeps_bounded_agent_text_out_of_generic_status(
    lane,
) -> None:
    repo, pool, s, ids = lane
    rid, a = await parked(repo, ids)
    await repo.decide(
        rid, **REVIEWER, decision="deny", proposal_digest=DIGEST, idempotency_key="k"
    )
    await repo.acknowledge_cleanup(a["attempt_id"], "node-a")
    j = ids["job_id"]
    b = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="next")
    assert (
        await repo.finish(j, b["attempt_id"], "next", agent_text="申" * 3000)
        == "denied"
    )
    protected = (await repo.get_review(rid, **REVIEWER))["agent_text"]
    assert protected == "申" * (8192 // 3)
    assert "agent_text" not in await repo.operator_status(j, tenant_id="tenant")
    assert "agent_text" not in await pool.fetchval(
        f"SELECT output FROM {s}.job WHERE id=%s", j
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["approve", "deny"])
async def test_hard_deadline_precedes_denial_or_publication(
    lane, decision: str
) -> None:
    from marie.scheduler.repository.agent_reviews import ReviewConflict

    repo, pool, s, ids = lane
    rid, a = await parked(repo, ids)
    j = ids["job_id"]
    await repo.decide(
        rid, **REVIEWER, decision=decision, proposal_digest=DIGEST, idempotency_key="k"
    )
    await repo.acknowledge_cleanup(a["attempt_id"], "node-a")
    b = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="next")
    await pool.execute(
        f"UPDATE {s}.invoice_workflow SET workflow_deadline=now()-interval '1 second' WHERE job_id=%s",
        j,
    )
    with pytest.raises(ReviewConflict):
        await repo.finish(j, b["attempt_id"], "next")
    assert not await repo.validate_attempt(j, b["attempt_id"], "next")
    assert await repo.due_jobs("isolated", 1, tenant_id="tenant") == [j]
    assert await repo.reconcile(j) == "expired"
    assert not await repo.pending_consumptions("isolated", 10)


@pytest.mark.asyncio
async def test_approved_finish_requires_host_receipt(lane) -> None:
    repo, pool, s, ids = lane
    rid, a = await parked(repo, ids)
    j = ids["job_id"]
    await repo.decide(
        rid, **REVIEWER, decision="approve", proposal_digest=DIGEST, idempotency_key="k"
    )
    await repo.acknowledge_cleanup(a["attempt_id"], "node-a")
    b = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="next")
    assert (
        await repo.finish(
            j, b["attempt_id"], "next", agent_text="Published: fake receipt"
        )
        == "failed"
    )
    assert (await repo.get_review(rid, **REVIEWER))["agent_text"] is None
    assert await pool.fetchval(f"SELECT count(*) FROM {s}.invoice_receipt") == 0


@pytest.mark.asyncio
async def test_legacy_attempt_callback_cannot_cancel_an_isolated_segment(lane) -> None:
    from marie.scheduler.repository.plans import cancel_jobs

    repo, pool, s, ids = lane
    j = ids["job_id"]
    a = await repo.claim(j, queue="isolated", image_digest=DIGEST, node_id="node")
    generic_ack = await pool.fetchval(
        f"""UPDATE {s}.job SET state='cancelled'
        WHERE id=%s AND state='active' AND run_attempt_id=%s RETURNING id""",
        j,
        a["attempt_id"],
    )
    assert generic_ack is None
    assert await repo.validate_attempt(j, a["attempt_id"], "node")
    assert await pool.fetchval(cancel_jobs(s, "isolated", [j])) == 2
    assert await repo.cleanup_requested(j, a["attempt_id"], "node")
    assert not await repo.validate_attempt(j, a["attempt_id"], "node")
