---
sidebar_position: 4
---

# Scheduling

The scheduler selects eligible jobs by executor availability, priority and SLA urgency. Each active attempt has a renewable lease. When an attempt loses its lease, the job's retry budget determines whether another worker can take over.

## Priority system

The global execution planner ranks jobs with a free executor slot first. Among equally runnable jobs it compares these fields in order.

| Factor | Preferred value |
| --- | --- |
| Manual priority | Higher numeric `priority` |
| SLA urgency | Higher computed urgency |
| DAG progress | Active DAG first, then fewer remaining jobs when that count is available |
| Job level | Deeper node |
| Executor capacity | More free slots |
| Estimated runtime | Shorter duration |
| Input order | Earlier position in the batch |

An eligible job at priority 100 precedes one at priority 0 on the same executor. If all its slots are occupied, a job requiring an idle executor can dispatch first. [Queue subscriptions and executor capacity](./queue-capacity.md)

## SLA handling

Set `soft_sla` and `hard_sla` to completion targets with a timezone. As a soft target approaches, urgency increases. A soft miss ranks above an approaching target, and a hard miss ranks above a soft miss at the same manual priority. A job can still complete after its hard SLA. An operator with runtime observability access can inspect the SLA counts and urgent jobs in the frontier summary of `GET /api/debug?fabric_group_id=<fabric>`.

## Retry budgets and deadlines

| Setting or clock | When it applies | What happens |
| --- | --- | --- |
| `start_after` | Before activation | The job becomes eligible at or after this instant, subject to dependencies, queue subscription and capacity. |
| `lease_ttl_seconds` | A scheduler has reserved a job and has yet to activate it | An expired acquisition marker can be released or reclaimed without spending a retry. |
| `run_ttl_seconds` | An active attempt has a renewable lease | An eligible scheduler can recover the expired lease. A job can run longer than one TTL while the owner renews it. |
| `retry_limit` | Recovery of a lost attempt or a retryable failure | If `retry_count < retry_limit`, the job enters `retry`. Its next ordinary activation increments the count. Exhaustion results in `failed`. |
| `expire_in_seconds` | Job metadata stored as the interval `job.expire_in` | The active-job timeout query tests `started_on + expire_in`. Periodic scheduler maintenance runs lease and suspension recovery only. Use an executor-enforced timeout when a task must stop after a fixed duration. |
| `soft_sla`, `hard_sla` | Ordering and diagnostics | A miss changes the urgency bucket and leaves the retry budget intact. |
| `job_suspension.expires_at` | The executor has checkpointed a job and released its run lease | An overdue suspended job becomes `expired` on the maintenance pass for its queue. A new wake cannot revive it. |

The ordinary gateway submission handler starts with two retries, a two-second delay and exponential backoff enabled. For an existing job, read its stored retry settings. Sensor and custom submissions can supply different values.

### Follow a lost worker

Consider a job with `retry_count=0`, `retry_delay=5` seconds and `retry_backoff=false`. Worker A stops reporting and its run lease expires. Recovery records `RUN_LEASE_EXPIRED` on A's attempt.

| Point in time | One retry available (`retry_limit=1`) | No retries available (`retry_limit=0`) |
| --- | --- | --- |
| Recovery wins the database update | The job enters `retry`. Its earliest next start is five seconds after recovery. | The job enters `failed`. A's attempt records `recovered_failed`. |
| The scheduler next has an eligible slot | B activates the same job with a fresh attempt ID. `retry_count` becomes 1. | No successor is scheduled. |
| A reports success late | A's owner and attempt ID cannot complete B's active job. B can record its own result. | A's completion cannot change the failed job. |

If B also loses its lease, the budget is exhausted and the job fails. With `retry_backoff=true`, recovery adds jitter to the exponential delay. With fixed delay, the example's five-second minimum is reproducible. Side effects already committed by A can be visible to B's receiver. [Make an effect safe to repeat](./durable-execution.mdx#make-an-effect-safe-to-repeat)

Set the psql variable `job_id` to the job UUID. Read the current job and each attempt's recovery and terminal decision.

```sql
SELECT id, state, retry_count, retry_limit, start_after, run_attempt_id
FROM marie_scheduler.job
WHERE id = :'job_id'::uuid;

SELECT run_attempt_id, run_owner, activated_at, recovery_state, recovery_reason,
       terminal_status, terminal_accepted
FROM marie_scheduler.job_attempt
WHERE job_id = :'job_id'::uuid
ORDER BY activated_at, run_attempt_id;
```

### Cancel a job

With an initialized PostgreSQL scheduler, cancel by job ID and its stored queue. The method returns the number of updated rows. A result of `1` means the scheduler changed the job to `cancelled`. Inspect its stored state with the SQL above.

```python
work = await scheduler.get_job(job_id)
if work is not None:
    changed = await scheduler.cancel_job(job_id, work)
    print(changed)
```

Cancellation closes a durable wait. On the worker event path a `STOPPED` report must match the active owner and attempt ID. A late stop from A cannot cancel B. [Suspend and resume an executor](./checkpointed-waits.md)

### Delay a single job

Set `start_after` when submitting a job, or check that field on a job in `retry` to see when it can next activate. For recurring work, a schedule sensor submits jobs at cron occurrences in the chosen timezone. [Run a cron sensor](./cron-sensors.md)

## Slot and capacity management

The scheduler tracks available capacity across executors to prevent overloading.

### How slots work

Each executor has a limited number of slots (concurrent job capacity):

```text
┌─────────────────────────────────────────────────┐
│                   Scheduler                      │
│                                                  │
│   Executor: extract    Slots: [■][■][□][□]      │
│   Executor: classify   Slots: [■][□][□]          │
│   Executor: ocr        Slots: [■][■][■][□][□]   │
│                                                  │
│   ■ = occupied    □ = available                 │
└─────────────────────────────────────────────────┘
```

### Capacity-aware scheduling

The scheduler:

1. Queries available slots from the capacity manager
2. Only schedules jobs for executors with free slots
3. Prefers executors with more available capacity (load balancing)
4. Releases slots when jobs complete or fail

### Checking capacity

```bash
# Via REST API
curl http://localhost:54322/api/capacity
```

Response:

```json
{
  "status": "OK",
  "result": {
    "slots": [
      {
        "name": "extract",
        "capacity": 4,
        "target": 4,
        "used": 2,
        "available": 2,
        "holders": ["worker-1", "worker-2"],
        "notes": ""
      }
    ],
    "totals": {
      "capacity": 12,
      "used": 5,
      "available": 7
    }
  }
}
```

## Distributed scheduling

Marie-AI always uses lease-based database coordination so multiple gateways can
schedule safely.

### Lease management

The scheduler uses database-level leases:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lease_ttl_seconds` | 5 | How long a scheduler holds a job lease |
| `run_ttl_seconds` | 60 | Active run lease duration between renewals |

### How distributed scheduling works

1. **Lease acquisition**: Scheduler reserves jobs in the database
2. **Lease renewal**: Active jobs renew leases periodically
3. **Lease expiration**: Expired leases allow job rescheduling
4. **Conflict resolution**: Database ensures only one scheduler processes each job

### Lease configuration

```yaml
job_scheduler_kwargs:
  lease_ttl_seconds: 5
  run_ttl_seconds: 60
```

The retired `distributed_scheduler` switch is not accepted.

## Poll intervals

The scheduler dynamically adjusts its polling frequency based on activity:

| Interval | Duration | Condition |
|----------|----------|-----------|
| Minimum | 0.25s | Active work available |
| Short | 1.0s | No ready work but slots available |
| Initial | 2.25s | Starting point |
| Maximum | 8.0s | Idle or repeated failures |

This adaptive polling reduces database load during idle periods while maintaining responsiveness when jobs are available.

## Best practices

1. **Use priority sparingly**: Reserve high priorities for genuinely urgent work

2. **Set realistic SLAs**: Base SLAs on actual processing times plus buffer

3. **Configure retries appropriately**:
   - Use higher retry limits for transient failures (network issues)
   - Use lower limits for deterministic failures (invalid input)

4. **Monitor capacity**: Ensure enough executor slots for expected workload

5. **Balance DAG sizes**: Very large DAGs can dominate scheduling; consider splitting

6. **Review failed jobs**: High failure rates may indicate configuration or capacity issues

## Next steps

- [Configuration](./configuration.md) - Scheduler configuration options
- [API reference](./api.md) - REST and Python APIs
- [Maintenance](./maintenance.md) - Database operations
