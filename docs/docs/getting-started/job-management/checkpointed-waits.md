---
title: Suspend and resume an executor
description: Record a checkpoint, release the worker, and trace the attempt that resumes after a wake event.
sidebar_position: 4.1
---

A checkpointed executor can return its worker slot while a job waits for a timer, external event or review. The scheduler stores the checkpoint and closes the active attempt in PostgreSQL. The executor supplies the checkpoint format and the code that restores it. The [Firecracker invoice worker](../../guides/invoice-sandbox.md) implements both.

## Suspend the active attempt

The following excerpt uses the Python scheduler's `SuspensionStore` from inside an executor integration. Supply the scheduler connection pool, the active job's ID, run owner and attempt ID, and the executor's encrypted checkpoint. The example waits up to one hour for a CloudEvent with the indicated source and type. The job must already have an authenticated organization.

```python
from datetime import datetime, timedelta, timezone
from marie.scheduler.suspension import SuspensionStore

store = SuspensionStore(pool)
wait = await store.suspend(
    job_id=job_id,
    run_owner=run_owner,
    run_attempt_id=attempt_id,
    reason="external_event",
    checkpoint=encrypted_checkpoint,
    wait_pattern={"source": ["urn:example:review"], "type": ["example.review.done"]},
    interrupt={"id": "review-1"},
    proposal={"document_id": "invoice-17"},
    expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
)
```

The job becomes `suspended`, its acquisition and run leases clear, and the closed attempt records `suspended`. Persist the wait before releasing execution resources. Once teardown succeeds, the executor or its trusted supervisor confirms cleanup for that same attempt. For a timer use `reason="timer"`, an empty `wait_pattern` and a timezone-aware `wake_at` earlier than `expires_at`. Maintenance publishes `ai.marie.timer.elapsed.v1` once for the due wait. A configured resume target processes the event.

## Deliver an early wake twice

In the runtime, route authorized events through a resume target. To reproduce the ordering at the storage boundary, run the following in a trusted integration harness after the excerpt above. Supply the admitted organization's ID. Send the wake while the previous attempt's cleanup is still pending.

```python
event = {
    "specversion": "1.0",
    "source": "urn:example:review",
    "type": "example.review.done",
    "id": "review-1-complete",
    "data": {"decision": "approve"},
}
receipt = await store.resume(wait["id"], event=event, organization_id=organization_id)
again = await store.resume(wait["id"], event=event, organization_id=organization_id)
assert again == receipt == {"suspension_id": wait["id"], "job_id": job_id}
```

| What arrives | Job state | Which attempt owns execution? |
| --- | --- | --- |
| First matching event | `suspended`. The wait records `resumed_at`. | None |
| Same event with the same contents | `suspended`. The caller gets the original receipt. | None |
| Confirmation after resources have been released | `created`, with `continuation_pending=true` | None until activation |
| A scheduler activates the continuation | `active`, same job, DAG and session, unchanged retry count | A fresh `run_attempt_id` |

After actual teardown the confirmation call is `await store.confirm_cleanup(wait["id"], run_attempt_id=attempt_id)`. If confirmation arrives first, the job stays suspended until the event arrives. A conflicting event for the same resolved wait or a confirmation with the wrong attempt ID raises `SuspensionConflict`. The invoice worker returns `{"job_suspension": {"id": wait["id"]}}` to its caller after recording cleanup.

On the next activation, use the job ID, owner and attempt ID from the new dispatch. Read the saved checkpoint under that authority before restoring your executor's native session.

```python
job, prior = await store.execution(
    job_id, run_owner=new_owner, run_attempt_id=new_attempt_id
)
if prior is not None:
    record, ciphertext = await store.load(
        prior["id"],
        organization_id=job["data"]["hitl_scope"]["organization_id"],
        run_owner=new_owner,
        run_attempt_id=new_attempt_id,
    )
    decision = record["resume_event"]["data"]["decision"]
```

The sample receives `decision == "approve"` and the same encrypted bytes it saved. The invoice worker verifies those bytes against the session, input digest, signed profile and interrupted tool call before passing the decision to Strands.

## Inspect an overdue wait

Set the psql variable `job_id` to the job UUID. The history query works even after expiry clears the job's current wait pointer.

```sql
SELECT j.state AS job_state, j.run_attempt_id AS current_attempt, j.retry_count,
       s.id AS wait_id, s.run_attempt_id AS suspended_attempt, s.state AS wait_state,
       s.expires_at, s.resumed_at, s.cleanup_confirmed_at
FROM marie_scheduler.job AS j
JOIN marie_scheduler.job_suspension AS s ON s.job_id = j.id
WHERE j.id = :'job_id'::uuid
ORDER BY s.created_at DESC;
```

An early wake has a `resumed_at` timestamp while `cleanup_confirmed_at` can still be null. If the deadline passes while the job is suspended, maintenance for its queue sets the job and wait to `expired`. A newly arriving wake is rejected. Cancellation also invalidates the wait. Reset requires confirmed cleanup and rotates the job's session so an old decision cannot restart it.

A typed approval or correction node in the HITL inbox uses a different execution path. Its executor polls while holding a worker slot. Choose the checkpointed path when review time must release execution capacity. [Human-in-the-loop workflow nodes](../../guides/hitl.md) · [Durable execution](./durable-execution.mdx)
