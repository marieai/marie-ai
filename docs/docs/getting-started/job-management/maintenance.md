---
sidebar_position: 7
---

# Maintenance

Database maintenance operations for the Marie-AI job scheduler. These SQL commands help you query, clean up, and manage job data.

:::warning
These operations modify database data directly. Always back up your database before running destructive commands like `TRUNCATE`.
:::

## Querying jobs

### List all jobs

View all jobs in the scheduler:

```sql
SELECT * FROM marie_scheduler.job;
```

### Filter by metadata

Query jobs by metadata fields stored in the `data` column:

```sql
SELECT *
FROM marie_scheduler.job
WHERE data->'metadata'->>'doc_type' = 'invoice'
  AND data->'metadata'->>'doc_id' = 'doc_id_0001';
```

### Filter by state

Query jobs in specific states:

```sql
-- Active jobs
SELECT * FROM marie_scheduler.job WHERE state = 'active';

-- Failed jobs
SELECT * FROM marie_scheduler.job WHERE state = 'failed';

-- Jobs pending retry
SELECT * FROM marie_scheduler.job WHERE state = 'retry';
```

### Filter by DAG

Query jobs belonging to a specific DAG:

```sql
SELECT * FROM marie_scheduler.job WHERE dag_id = 'my-dag-id';
```

### Job statistics

Get job counts by state:

```sql
SELECT state, COUNT(*) as count
FROM marie_scheduler.job
GROUP BY state
ORDER BY count DESC;
```

## Cleanup operations

### Retain history while purging terminal DAGs

Use `marie_scheduler.purge_dags_older_than(hours, planner)` to remove terminal DAGs and their live records. The cutoff uses the DAG's `completed_on` timestamp and requires a positive number of hours. Eligible DAG states are `completed`, `failed`, `cancelled` and `expired`. Every remaining child must be `completed`, `skipped`, `expired`, `cancelled` or `failed`. An active or suspended child excludes the entire DAG. The function skips locked candidate DAG rows, which can qualify on a later run.

| Record | After a qualifying purge |
| --- | --- |
| `dag`, `job`, `job_attempt` | The live plan, its nodes and every attempt for that DAG are deleted. The function returns the number of DAGs and live jobs removed. It does not return an attempt count. |
| `job_suspension` | Foreign-key deletion removes the wait, checkpoint bytes, cleanup state and accepted wake receipt. An old suspension ID can no longer supply a checkpoint. |
| Job dependencies and projections | Rows referencing the purged jobs in `job_dependencies`, `job_search_document` and `llm_job_route` are removed. The DAG's `dag_asset_map` rows also cascade. |
| `dag_history`, `job_history` | Existing state-change history remains available under the original IDs. The purge suppresses the DAG delete-history trigger and DAG deletion notification. These tables have a separate retention boundary. |
| Optional invoice example | The `marie_workflow_examples.invoice_note` publication and its receipt cascade with the job when the example is installed. External destinations apply their own retention policies. |

Rehearse in a disposable database or a restored copy. In `psql` choose a planner containing a terminal DAG more than 24 hours old. The call works on **every eligible DAG for that planner**. Omitting the planner, passing `NULL`, or passing a blank name includes all planners. This example always ends with `ROLLBACK`.

```sql
\prompt 'Fixture planner name: ' planner
\prompt 'Terminal DAG UUID for this planner: ' dag_id
BEGIN;
CREATE TEMP VIEW retention_sample AS
SELECT
  (SELECT count(*) FROM marie_scheduler.dag WHERE id = :'dag_id'::uuid) AS dags,
  (SELECT count(*) FROM marie_scheduler.job WHERE dag_id = :'dag_id'::uuid) AS jobs,
  (SELECT count(*) FROM marie_scheduler.job_attempt WHERE dag_id = :'dag_id'::uuid) AS attempts,
  (SELECT count(*) FROM marie_scheduler.job_suspension WHERE dag_id = :'dag_id'::uuid) AS waits,
  (SELECT count(*) FROM marie_scheduler.dag_history WHERE id = :'dag_id'::uuid) AS dag_history,
  (SELECT count(*) FROM marie_scheduler.job_history WHERE dag_id = :'dag_id'::uuid) AS job_history;
SELECT * FROM retention_sample;
SELECT * FROM marie_scheduler.purge_dags_older_than(24, :'planner');
SELECT * FROM retention_sample;
ROLLBACK;
```

In a rehearsal with one completed DAG, two jobs, two attempts and one prior wait, the purge returned one DAG and two jobs. All four live counts fell to zero. Four DAG history rows and eight job history rows remained. Capture any required attempt or wait evidence before committing a real purge. To exercise a fixture that already has a terminal wait and two jobs, run the following command from the repository root with Docker and the project Python test environment.

```bash
tools/stress/with_scheduler_test_services.sh .venv/bin/python -m pytest -q \
  tests/integration/scheduler/test_suspension_upgrade.py::test_purge_removes_terminal_suspension_history \
  tests/unit/scheduler/test_dag_retention_sql.py
```

### Purge all jobs

Remove all job data (use with caution):

```sql
-- Clear current jobs
TRUNCATE marie_scheduler.job;

-- Clear job history
TRUNCATE marie_scheduler.job_history;

-- Clear worker state (if used)
TRUNCATE kv_store_worker;
TRUNCATE kv_store_worker_history;
```

### Purge completed jobs

Remove only completed jobs older than a specific date:

```sql
DELETE FROM marie_scheduler.job
WHERE state = 'completed'
  AND completed_on < NOW() - INTERVAL '7 days';
```

### Purge failed jobs

Remove failed jobs after investigation:

```sql
DELETE FROM marie_scheduler.job
WHERE state = 'failed'
  AND completed_on < NOW() - INTERVAL '30 days';
```

### Archive old jobs

Move old jobs to the archive table:

```sql
INSERT INTO marie_scheduler.archive
SELECT * FROM marie_scheduler.job
WHERE state IN ('completed', 'failed', 'cancelled', 'expired')
  AND completed_on < NOW() - INTERVAL '7 days';

DELETE FROM marie_scheduler.job
WHERE state IN ('completed', 'failed', 'cancelled', 'expired')
  AND completed_on < NOW() - INTERVAL '7 days';
```

## Queue management

### Create a queue

Create a new queue with custom settings:

```sql
-- Queue with 1 retry
SELECT marie_scheduler.create_queue('extract', '{"retry_limit":1}'::json);

-- Queue with 2 retries
SELECT marie_scheduler.create_queue('high-priority', '{"retry_limit":2}'::json);
```

### List queues

View all configured queues:

```sql
SELECT * FROM marie_scheduler.queue;
```

### Update queue settings

Modify queue retry limits:

```sql
UPDATE marie_scheduler.queue
SET retry_limit = 3
WHERE name = 'extract';
```

## DAG operations

### Get next job in DAG

Find the next ready job in a DAG (jobs with all dependencies completed):

```sql
SELECT j.*
FROM marie_scheduler.job AS j
WHERE j.state < 'active'
  AND NOT EXISTS (
      SELECT 1
      FROM marie_scheduler.job AS d
      WHERE d.id IN (
          SELECT value::uuid
          FROM jsonb_array_elements_text(j.dependencies)
      )
      AND d.state != 'completed'
  )
ORDER BY j.priority DESC, j.created_on ASC
LIMIT 1;
```

### List DAGs

View all DAGs:

```sql
SELECT * FROM marie_scheduler.dag;
```

### DAG progress

Check progress of a specific DAG:

```sql
SELECT
    dag_id,
    COUNT(*) as total_jobs,
    COUNT(*) FILTER (WHERE state IN ('completed', 'skipped')) as completed,
    COUNT(*) FILTER (WHERE state = 'active') as active,
    COUNT(*) FILTER (WHERE state = 'failed') as failed,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE state IN ('completed', 'skipped', 'failed', 'cancelled', 'expired'))
        / NULLIF(COUNT(*), 0),
        1
    ) as progress_pct
FROM marie_scheduler.job
WHERE dag_id = 'my-dag-id'
GROUP BY dag_id;
```

## Monitoring queries

### Stuck jobs

Find jobs that have been active too long:

```sql
SELECT *
FROM marie_scheduler.job
WHERE state = 'active'
  AND started_on < NOW() - INTERVAL '1 hour';
```

### Retry analysis

Analyze job retry patterns:

```sql
SELECT
    name,
    AVG(retry_count) as avg_retries,
    MAX(retry_count) as max_retries,
    COUNT(*) as total_jobs
FROM marie_scheduler.job
WHERE retry_count > 0
GROUP BY name
ORDER BY avg_retries DESC;
```

### Throughput metrics

Calculate job throughput:

```sql
SELECT
    DATE_TRUNC('hour', completed_on) as hour,
    COUNT(*) as completed_jobs
FROM marie_scheduler.job
WHERE state = 'completed'
  AND completed_on > NOW() - INTERVAL '24 hours'
GROUP BY DATE_TRUNC('hour', completed_on)
ORDER BY hour;
```

## Schema reference

### Job table columns

| Column | Type | Description |
|--------|------|-------------|
| `id` | `uuid` | Unique job identifier |
| `dag_id` | `uuid` | DAG association |
| `name` | `text` | Executor endpoint |
| `priority` | `integer` | Scheduling priority |
| `data` | `jsonb` | Job payload |
| `state` | `text` | Current state |
| `retry_count` | `integer` | Current retry count |
| `retry_limit` | `integer` | Maximum retries |
| `created_on` | `timestamptz` | Creation time |
| `started_on` | `timestamptz` | Execution start |
| `completed_on` | `timestamptz` | Completion time |
| `soft_sla` | `timestamptz` | Target completion |
| `hard_sla` | `timestamptz` | Deadline |
| `dependencies` | `jsonb` | Dependent job IDs |

## Best practices

1. **Schedule regular cleanup**: Run purge operations during low-traffic periods

2. **Monitor table sizes**: Large job tables impact query performance

3. **Use archive table**: Move old jobs to archive instead of deleting

4. **Index commonly queried fields**: Add indexes for frequent filter conditions

5. **Back up before maintenance**: Always have a backup before destructive operations

## Related documentation

- [Job lifecycle](./job-lifecycle.md) - Understanding job states
- [Configuration](./configuration.md) - Database setup
- [API reference](./api.md) - Programmatic access
