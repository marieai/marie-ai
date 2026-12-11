---
title: Qualify gateway failover
sidebar_position: 14
---

# Qualify gateway failover

A stalled run can be waiting for a parent, an executor slot, a wake event or recovery of an expired lease. Start with the run ID. To test recovery itself, use the two-gateway fixture below. It kills a process that owns active attempts and checks progress on the surviving gateway before starting a replacement.

## Identify what the run is waiting for

In `psql`, enter the submitted DAG UUID or an individual job UUID. The query returns the jobs in that DAG, the number of unfinished prerequisites and the most recent wait attached to each job via its current suspension ID.

```sql
\prompt 'Run or job UUID: ' run_id
WITH target AS (
    SELECT id FROM marie_scheduler.dag WHERE id = :'run_id'::uuid
    UNION
    SELECT dag_id FROM marie_scheduler.job WHERE id = :'run_id'::uuid
)
SELECT j.id, j.name AS queue, j.data #>> '{metadata,on}' AS endpoint,
       j.state, j.start_after, j.run_owner, j.run_attempt_id, j.run_lease_expires_at,
       (SELECT count(*) FROM marie_scheduler.job_dependencies e
        JOIN marie_scheduler.job p ON p.id = e.depends_on_id
        WHERE e.job_id = j.id AND p.state NOT IN ('completed', 'skipped')) AS blocked_on,
       s.reason, s.state AS wait_state, s.wake_at, s.expires_at, s.cleanup_confirmed_at
FROM marie_scheduler.job j
LEFT JOIN marie_scheduler.job_suspension s ON s.id = j.current_suspension_id
WHERE j.dag_id IN (SELECT id FROM target)
ORDER BY j.job_level, j.created_on;
```

| Observation | What to check next |
| --- | --- |
| A queued child has `blocked_on > 0` | Inspect its parents in the DAG. A pending parent and a failed parent require different action. |
| A due, queued job has zero blockers and no active attempt | Check the queue subscription and requested endpoint. In m3top compare eligible registered capacity with available slots. Zero eligible executors indicates a routing or registration issue. Occupied slots on an eligible executor indicate contention. |
| A job is `suspended` | Read its wait reason and deadline. A continuation needs a matching wake and confirmation that the prior execution was cleaned up. |
| An `active` attempt has a past `run_lease_expires_at` | Look up the job in `marie_scheduler.job_attempt`. Compare the old attempt's `recovery_at` and `recovery_state` with the next attempt's `activated_at` and `run_owner`. Recovery can end in failure when the retry budget is exhausted. |

If the query returns no jobs, check the database, gateway admission logs and retained DAG history. The SQL troubleshooting guide includes queries for each lookup. [Scheduler SQL troubleshooting](./scheduler-sql-troubleshooting.md) · [m3top](./m3top.md) · [Durable execution](../job-management/durable-execution.mdx)

## Remove an active gateway in a disposable deployment

Run from the Marie AI checkout with Docker, the project Python test environment and `jq`. The wrapper creates PostgreSQL and etcd on private loopback ports and removes its service containers and network after the command. The test starts its own gateway processes. Leave the live gateway processes running.

```bash
report_dir=$(mktemp -d)
MARIE_SUSPENSION_HA_REPORT="$report_dir/ha-report.json" \
MARIE_SUSPENSION_HA_WORKLOAD=failover MARIE_SUSPENSION_HA_GATEWAYS=2 \
MARIE_SUSPENSION_HA_CAPACITY=4 MARIE_SUSPENSION_HA_DAGS=10 \
tools/stress/with_scheduler_test_services.sh .venv/bin/python -m pytest -q \
  tests/integration/scheduler/test_gateway_suspension_ha.py::test_two_gateway_processes_suspend_wake_failover_and_restart
```

Inspect the report from the passing test. The `topology` entries identify processes and scheduler owners. Each `fault_timeline` entry includes cumulative dispatch counts by gateway and PID.

```bash
jq '{topology: [.topology[] | {gateway, pid, owner}],
     phases: [.fault_timeline[] | {phase, dispatches}],
     killed_attempts, recovered_attempts, retry_count, accepted_wakes,
     duplicate_wakes, durable_event_deliveries, effects, dags, jobs,
     final_run_or_queue_leases, final_tickets, final_available_capacity}' \
  "$report_dir/ha-report.json"
```

1. Find `active_gateway_sigkill` after `active_owner_selected`. Each entry in `killed_attempts` contains the job and attempt IDs of work owned by that process. Its attempt ID must also appear in `recovered_attempts`.
2. Find `survivor_completed_wake_while_peer_down` before `restarted_process_dispatched`. Compare the dispatch counts across those phases and the gateway names in `topology`. A survivor finishes a workflow before the replacement exists. The fixture then pauses the survivors briefly to prove that the new PID can dispatch an exclusive probe.
3. At `final_drain`, expect 10 completed DAGs, 30 completed scheduler nodes, 10 fixture effects and 10 durable event deliveries. Each wake pair produces one accepted and one duplicate response. Final ticket and lease counts are zero, with all four slots available.

This exercise uses the production invoke and event HTTP handlers, authentication, independent schedulers and event routers, PostgreSQL attempt and wait records, and etcd capacity reservations. The executor transport, runtime status store, checkpoint bytes and SQL effect are fixtures. A run with a real worker and model has additional startup, resource and side-effect behavior. For sustained coordination measurements, see [Benchmark scheduler capacity](./scheduler-benchmark.md).
