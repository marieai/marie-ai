---
title: Run a cron sensor
description: Schedule recurring work in local time and inspect the occurrence Marie admits after downtime.
sidebar_position: 4.3
---

A schedule sensor evaluates a five-field cron expression in an IANA timezone and records the selected occurrence in UTC. The first ordinary evaluation records the current time as its cursor. Later evaluations can submit the latest due occurrence. For a one-off delay on an existing job, set [`start_after`](./scheduling.md#delay-a-single-job).

## Register and observe a schedule

Use a disposable scheduler database and a running Marie gateway with the sensor worker enabled (`sensors.enabled: true`). Its sensor storage and job scheduler must point to that database. Choose a registered planner and queue for which you have working inputs and executor capacity. The following psql session uses the `mock_connector_tool` planner from the repository's scheduler admission fixture. Replace that value and supply the planner's input in `run_config` to exercise your own workflow.

```sql
\set planner mock_connector_tool
INSERT INTO marie_scheduler.sensor
    (external_id, name, sensor_type, status, target_job_name,
     minimum_interval_seconds, config)
VALUES (
    gen_random_uuid(), 'Saturday Chicago run', 'schedule', 'active', :'planner', 30,
    jsonb_build_object('cron', '0 2 * * 6', 'timezone', 'America/Chicago',
                       'run_config', jsonb_build_object('planner', :'planner'))
)
RETURNING id AS sensor_id \gset

SELECT status, cursor, last_run_key FROM marie_scheduler.sensor
WHERE id = :'sensor_id'::uuid;

SELECT status, skip_reason, cursor, run_ids, error_message
FROM marie_scheduler.sensor_tick
WHERE sensor_id = :'sensor_id'::uuid
ORDER BY started_at DESC LIMIT 5;
```

The worker polls active sensors. The schedule is 02:00 every Saturday in Chicago. A new sensor's first tick is `skipped`, with a next-scheduled time and no run IDs. After a due occurrence is admitted, expect a `success` tick, a run ID and a cursor equal to the selected UTC occurrence. Inspect `error_message` on a failed tick. To observe a run in minutes, use `* * * * *` when creating the disposable sensor. After the exercise, stop subsequent evaluations in the same psql session.

```sql
UPDATE marie_scheduler.sensor SET status = 'inactive' WHERE id = :'sensor_id'::uuid;
```

## Read the cursor after downtime

Suppose the Saturday sensor last recorded `2026-10-01T00:00:00+00:00`. It then misses several Saturdays, including the November clock change. Evaluate it on Sunday, November 22 at 12:00 UTC.

| Observation | Expected result |
| --- | --- |
| Latest due local occurrence | Saturday, November 21 at 02:00 CST |
| Number of run requests | One, for `2026-11-21T08:00:00+00:00` |
| Run configuration | `scheduled_at` equals that UTC timestamp and `cron` is `0 2 * * 6` |
| Cursor after successful admission | `2026-11-21T08:00:00+00:00` |
| Repeat evaluation with that cursor and no later occurrence due | Zero run requests |

The October Saturdays occurred at 07:00 UTC during daylight time. The sensor coalesces the backlog into the latest occurrence. Its run key combines `schedule`, the sensor ID and the UTC occurrence. A worker that sees its previous scheduled job in `created`, `retry` or `active` records a skipped tick with reason `Previous scheduled job is pending or running`.

## Check a clock change

In the same `America/Chicago` timezone, `30 2 * * *` has no local 02:30 on March 8, 2026. A sensor caught up through March 7 skips the missing time. With `30 1 * * *`, November 1 has two local 01:30s. The first maps to `06:30 UTC` and fires once. The second, at `07:30 UTC`, adds no occurrence. Run the deterministic evaluations from the Marie AI checkout.

```bash
python -m pytest -q tests/sensors/test_schedule_sensor.py
```
