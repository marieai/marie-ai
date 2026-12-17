# Marie-AI SQL Schema

This directory contains the SQL schema definitions for the Marie-AI scheduler database.

## Schema Overview

All tables are created in the `marie_scheduler` schema (configurable via `{schema}` placeholder).

### File Naming Convention

Files use 3-digit numbered prefixes for explicit load ordering:
- `001_schema.sql` - Schema creation
- `002_enums.sql` - Enum types
- `003_version.sql` - Version tracking
- `005_job.sql` - Main job table
- etc.

Files are auto-discovered and loaded in lexical order by
`AsyncJobRepository.create_tables()`: numbered files in this directory first,
then files in `lease/`. The ordered SQL files are the deployment contract; do
not add separate ordering metadata that can drift from the artifacts.

### Directory Structure

```
schema/
├── 001_schema.sql ... 043_*.sql   # Core schema files (auto-loaded)
├── lease/                          # Lease management functions
│   ├── 001_lease_jobs_by_id.sql
│   └── ...
├── dev/                            # Development/test files (NOT auto-loaded)
│   ├── cleanup.sql
│   └── ...
└── monitoring/                     # throughput_analysis.sql is explicitly loaded
    └── ...
```

## Shared Tables (Source of Truth)

These tables are defined here and also used by Marie-Studio:

| Table | File | Description |
|-------|------|-------------|
| `job` | 005_job.sql | Main job queue (partitioned) |
| `dag` | 007_dag.sql | DAG workflow definitions and admission projection |
| `queue` | 004_queue.sql | Queue configuration |
| `job_dependencies` | 017_job_dependencies.sql | Job dependency tracking |
| `job_history` | 006_job_history.sql | Job state change history |
| `dag_history` | 008_dag_history.sql | DAG state and admission projection history |
| `schedule` | 009_schedule.sql | Cron-based scheduling |
| `subscription` | 010_subscription.sql | Event subscriptions |
| `archive` | 011_archive.sql | Archived jobs |
| `llm_queue_fabric_config` | 066_llm_queue_scheduler.sql | Runtime Fabric scoped LLM dispatch scheduler policy |
| `llm_queue_pool` | 066_llm_queue_scheduler.sql | Configured LLM dispatch pools used as DRR lanes |
| `version` | 003_version.sql | Schema version tracking |

## When Making Changes

### Adding New Columns

1. Create a new numbered file (e.g., `044_add_new_column.sql`)
2. Use idempotent pattern:
   ```sql
   DO $$ BEGIN
       ALTER TABLE {schema}.table_name ADD COLUMN new_column TYPE;
   EXCEPTION
       WHEN duplicate_column THEN NULL;
   END $$;
   ```
3. Build and deploy a Marie-AI image containing `config/psql`
4. Notify Marie-Studio team to update Prisma schema

### Adding New Tables

1. Create a new numbered file
2. Use `CREATE TABLE IF NOT EXISTS {schema}.table_name`
3. Add appropriate indexes and comments

### Modifying Existing Tables

1. Update the base table definition when the release includes a coordinated,
   complete database migration.
2. Update dependent triggers, functions, indexes, and shared ORM definitions in
   the same change.
3. Use a forward `ALTER TABLE` migration when older application versions must
   remain deployable during a rolling upgrade.
4. Remember that `CREATE TABLE IF NOT EXISTS` does not alter an existing table;
   production databases still require the coordinated migration before the new
   application starts.

## Sync with Marie-Studio

Marie-Studio uses Prisma ORM and maintains its own schema definitions. When this schema changes:

1. Marie-AI changes are deployed first
2. Marie-Studio runs `prisma db pull` to introspect changes
3. Or manually updates Prisma models to match

### Schema Separation

- **marie_scheduler** holds scheduled jobs, attempts, MCP registrations and resource cleanup.
- **marie_runtime** holds shared identity and agent conversations. [132_agent_conversations.sql](132_agent_conversations.sql) owns the thread, message and tool outcome schema. [Revision 133](133_agent_thread_assistant.sql) adds the saved assistant ID. Studio exposes read-only agent model settings, installed datasources and workflow templates here.
- **marie_studio**: Studio-only tables (owned by Marie-Studio)

Marie-AI is not aware of `marie_studio` tables. This allows Marie-AI to run independently.

## Deployment Ownership

`config/psql` is the canonical SQL source for the application revision. Packaged
copies, including Helm files and external runtime mounts, must match the
effective SQL files from that same revision. Point `MARIE_PSQL_DIR` and
`MARIE_SCHEMA_DIR` at the packaged image paths or an explicitly managed external
runtime mount. An explicit `MARIE_SCHEMA_DIR` overrides the schema path derived
from `MARIE_PSQL_DIR`.

Updating the source checkout does not update `/mnt/data/marie-ai/config/psql` or
database objects. Follow [Scheduler database backups and upgrades](../../../docs/docs/getting-started/deployment/scheduler-database-upgrades.md)
to compare these locations, export backups through Docker, and rehearse upgrades
while preserving existing data.

`config/psql/schema` is the only active scheduler schema tree. Do not create
parallel `schema-v*` or environment-specific schema directories.

## Canonical Function Definitions

Maintain the `activate_from_lease` overloads together in
[`lease/002_activate_from_lease.sql`](lease/002_activate_from_lease.sql).
The five-argument executor call supplies attempt IDs from its ticket reservations.
The four-argument control-flow call generates attempt IDs and calls the same
implementation. Both return the job ID and attempt ID for each successful
activation. Fresh installs and the Helm bundle use this definition.

Edit an existing function in its owning file. The installer replays the whole
bundle in order. A later file defining the same PostgreSQL signature replaces
the earlier body on every install. Keep supported overloads together and use
`DROP FUNCTION IF EXISTS` with the exact argument types to retire an overload.

| Function | Owning file |
| --- | --- |
| `hydrate_frontier_dags()` | [lease/008_hydrate_frontier.sql](lease/008_hydrate_frontier.sql) |
| `resolve_dag_state(uuid)` | [021_resolve_dag_state.sql](021_resolve_dag_state.sql) |
| `notify_dag_state_change()` | [039_notify_dag_state_change.sql](039_notify_dag_state_change.sql) |
| `event_bus_publish_dag_phase(uuid, text)` | [115_job_event_scope.sql](115_job_event_scope.sql) |
| `admission_candidate_dags` overloads | [lease/018_queue_scoped_admission.sql](lease/018_queue_scoped_admission.sql) |
| `claim_expired_run_leases(text[], integer)` | [lease/019_queue_scoped_run_recovery.sql](lease/019_queue_scoped_run_recovery.sql) |
| `job_update_trigger_function()` | [lease/012_job_update_trigger_function.sql](lease/012_job_update_trigger_function.sql) |
| `release_expired_leases(integer)` | [lease/014_release_expired_leases.sql](lease/014_release_expired_leases.sql) |
| `purge_dags_older_than(integer, text)` | [130_execution_resource.sql](130_execution_resource.sql) |
| `cleanup_old_events(integer)` | [106_event_bus.sql](106_event_bus.sql) |

For an external mount, deploy the complete matching SQL directory and check for
files present only on the mount. Copying new files over an old tree can leave
superseded SQL in the install order.

## Testing Changes

Scheduler schema version 96 introduces required queue scope arguments for
admission and expired-run claims. See [queue consumption and coordinated
rollout](../../../docs/scheduler/queue-consumer-isolation.md) before upgrading or
rolling back. The new forward lease definitions retire their unscoped overloads;
existing lease and attempt-activation interfaces remain unchanged.

Test fresh installation against an empty disposable database. For databases with
existing jobs or history, verify a full backup and rehearse the upgrade on an
isolated restored copy. Do not drop the scheduler schema or delete its version
marker to repair a missing function. The [database upgrade guide](../../../docs/docs/getting-started/deployment/scheduler-database-upgrades.md)
explains why a current marker can coexist with stale function definitions.

## Placeholder Substitution

All SQL files use `{schema}` placeholder which is replaced at runtime with the actual schema name (default: `marie_scheduler`).

```sql
-- In file:
CREATE TABLE {schema}.job (...)

-- At runtime (after substitution):
CREATE TABLE marie_scheduler.job (...)
```
