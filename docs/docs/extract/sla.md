---
sidebar_position: 7
---

# SLA-based job priority

When two jobs can use the same available executor slot, the scheduler compares their stored manual priority first. Higher values run first. At equal manual priority, the job with greater SLA urgency ranks ahead. Waiting for a worker slot, a prerequisite or a scheduled start can still delay either job. [Queue subscriptions and executor capacity](../getting-started/job-management/queue-capacity.md)

## SLA fields

Set `soft_sla` to the preferred completion time and `hard_sla` to the final completion target. Use timestamps with explicit timezones. Passing a deadline raises a job’s urgency. The job can still run, retry or complete after its deadline.

## Priority strategy

The planner computes urgency from the current time when it ranks candidates. With the default 15-minute interval, consider two ready jobs for one executor. Both have manual priority 10. Invoice A missed its soft target 20 minutes ago and has no hard miss. Invoice B’s soft target is 20 minutes away.

| Job | Computed urgency | Result |
| --- | ---: | --- |
| Invoice A | 501 | Takes the available slot. |
| Invoice B | 498 | Waits for the next slot. |

If an operator raises B’s manual priority to 20 before either job is dispatched, B ranks first. A hard miss carries a higher urgency than a soft miss when manual priorities are equal. The urgency calculation preserves the stored manual priority.

## Inspect a deadline

On a gateway where you have runtime observability access, inspect the frontier summary from `GET /api/debug?fabric_group_id=<fabric>`. Its SLA counts and most urgent jobs identify work to investigate. Use the job’s attempt and lease history to determine whether recovery is under way. [Retry budgets and deadlines](../getting-started/job-management/scheduling.md#retry-budgets-and-deadlines)
