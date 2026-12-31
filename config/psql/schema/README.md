# Marie-AI SQL Schema

This directory contains the SQL schema definitions for the Marie-AI scheduler database.

## Schema Overview

The scheduler uses one schema, `marie_scheduler`. Shared records live in `marie_runtime`.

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
       ALTER TABLE marie_scheduler.table_name ADD COLUMN new_column TYPE;
   EXCEPTION
       WHEN duplicate_column THEN NULL;
   END $$;
   ```
3. Build and deploy a Marie-AI image containing `config/psql`
4. Notify Marie-Studio team to update Prisma schema

### Adding New Tables

1. Create a new numbered file
2. Use `CREATE TABLE IF NOT EXISTS marie_scheduler.table_name`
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

- **marie_scheduler** owns the execution of agent workflows, including DAGs, jobs, attempts and resource cleanup.
- **marie_runtime** holds shared identity, conversations and the inputs used to admit and run work. [139_shared_catalog.sql](139_shared_catalog.sql) defines the records listed below. [140_agent_catalog.sql](140_agent_catalog.sql) defines the agent functions and views over runtime records. Neither file reads Studio.
- **Session checkpoint history** is optional. [142_agent_checkpoints.sql](142_agent_checkpoints.sql) adds private snapshots and an operator restore function. See [scheduled agent conversations](../../../deploy/marie_sandbox/README.md#scheduled-agent-conversations) for worker configuration and retention.
- **Workflow selection** uses `marie_runtime.workflow_dags` and `marie_runtime.workflow_jobs`. [141_workflow_selection.sql](141_workflow_selection.sql) installs the views and restricted reader role.
- **marie_studio** owns workspaces, query plan templates, extension packages, installs, providers, tool and agent definitions, and settings. Studio publishes the fields needed for execution in the same transaction as each edit.

| Runtime input | Use |
| --- | --- |
| `agent_execution` | Check agent access, package digest, tool policy and model override before dispatch. |
| `agent_model_choices` | Resolve the chat model and fallback for the scheduler and executor. |
| `agent_session_pins` | Keep the same package digest and runtime group across jobs in a conversation. |
| `agent_tool_grants` | Apply the same tool eligibility rules in Studio and during scheduling. |
| `workspace_identity`, `workspace_membership` | Authorize saved personal agents against the active workspace and discovered tools using [143_agent_mcp_tools.sql](143_agent_mcp_tools.sql). |
| `agent_mcp_public_tools` | Approve individual credential-free MCP tools for organization agents. |
| `query_plan_routes` | Verify the organization, planner and runtime groups during knowledge base submission. |
| `organization_extension_tools`, `datasource_grants`, `plugin_credential_slots`, `plugin_credential_grants` | Resolve available tools, datasource execution policy and credential references. Secret values stay out of the catalog. |

Install the complete numbered SQL bundle before initializing Studio. An empty catalog grants no tools. For separate database roles, grant the Studio login membership in `marie_workflow_reader`, access to publish the runtime inputs and execution of `marie_runtime.agent_package_tool_catalog(uuid,uuid,uuid[],text)`. Studio also needs execution of `marie_runtime.agent_mcp_tool_catalog(uuid,uuid,uuid[])`. Give the scheduler and workers execution of `marie_runtime.agent_package_tool_allowed(uuid,uuid,uuid,boolean,text)` and `marie_runtime.agent_mcp_tool_allowed(uuid,uuid,uuid)`. The trusted worker reads the connection from the scheduler's MCP registration at dispatch. Keep the private tool bindings restricted to the operator.

### Install workspace identity on an empty database

Use the matching runtime and Studio bundles together. Apply the entire runtime schema, then run Studio setup. The identity tables in [102_shared_runtime_identity.sql](102_shared_runtime_identity.sql) precede the MCP functions. [145_federated_identity.sql](145_federated_identity.sql) binds immutable provider subjects to organization memberships. Studio's `workspace-identity.sql` creates the runtime identity and personal Admin grant in the same transaction as a workspace. Publishing the execution catalog preserves those rows. Deleting a workspace archives its identity.

Suspending organization membership suspends that user's workspace grants. Restoring organization membership leaves those grants suspended. Until the team membership screen is available, a trusted administrator must review and reactivate each workspace membership explicitly. Review existing keys before restoring access because an enabled key can resolve again once access returns.

Studio issues personal keys for one workspace. Rotation preserves the workspace, principal and grants. The database rechecks live membership when resolving the key digest. For a separate Studio role, grant execution of `marie_runtime.resolve_workspace_key(text)` and the required table privileges to that trusted role. The function uses invoker rights. Keep public execution revoked. The gateway resolves workspace and deployment keys through the same PostgreSQL registry. See [Gateway credentials](../../../docs/gateway-credentials.md) for setup and verification.

Use [organization event credentials](../../../docs/event-bus.md#enroll-an-application) for event grants. Organization event grants remain separate from gateway job submission.

### Publish a tool for organization agents

Keep the workspace lookup function and approval writes restricted to the database operator. Review the server URL, workspace and discovered schema first. Bind the organization, workspace and reviewed tool UUIDs to `$1`, `$2` and `$3`.

```sql
INSERT INTO marie_runtime.agent_mcp_public_tools
    (organization_id, tool_id, workspace_id)
SELECT $1::uuid, c.tool_id, c.workspace_id
FROM marie_runtime.agent_mcp_workspace_tools($1, $2, ARRAY[$3]::uuid[]) c
JOIN marie_scheduler.mcp_server_registrations s ON s.id=c.server_id
WHERE s.auth_type='none' AND s.headers='{}'::jsonb
ON CONFLICT DO NOTHING;
```

Only enabled, active Streamable HTTP registrations with no authentication or custom headers qualify. An organization agent must also have the tool explicitly enabled. Changing the organization, workspace, destination, tool name or input schema invalidates the approval. Revoke the grant by deleting the row for that organization and tool ID. A personal agent uses its creator's active workspace in the organization. Changing workspace ownership alone does not affect either path.

## Revision 139 upgrade

Fresh installations use the normal scheduler and Studio bootstrap. For an existing database, pause writers and back up the database first. Use one database session as the owner. Run the following files inside one transaction, starting with `BEGIN;` and ending with `COMMIT;`. On any error, run `ROLLBACK;`.

1. Only if `marie_runtime.organization_extension_tools` is still a Studio-backed view, run [prepare-execution-catalog.sql](../../../tools/runtime/prepare-execution-catalog.sql).
2. Apply [139_shared_catalog.sql](139_shared_catalog.sql), [143_agent_mcp_tools.sql](143_agent_mcp_tools.sql) and [144_mcp_workspace_scope.sql](144_mcp_workspace_scope.sql) with `{schema}` set to your scheduler schema.
3. Run Studio's `packages/@marie/db/prisma/invariants/publish-execution.sql` to populate the runtime tables and install publication triggers. This rebuilds the runtime destinations. Check for independently populated records before proceeding.
4. Apply [140_agent_catalog.sql](140_agent_catalog.sql).

If the tables and functions already exist but the runtime destinations are empty and the publisher is missing, only step 3 is needed. Verify the agent and model records after publication. Restore any custom grants on replaced objects.

[146_agent_web_tools.sql](146_agent_web_tools.sql) registers the managed web tool bindings. Apply it before Studio publishes the web tools. The runtime grants neither tool by default.

Start the gateway with the full bundle through revision 146 in its configured schema directory. It checks the numbered files on disk before connecting to apply the upgrade and records the version after successful installation. Do not manually update `marie_scheduler.version`.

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

## Scheduler schema names

Use `marie_scheduler` directly in new SQL, including table, type and function
references. For example, use `marie_scheduler.processor_definitions` and
`marie_scheduler.processor_category`. The installer still expands `{schema}`
to `marie_scheduler` in older files. Omit schema-name checks in new migrations.

Apply [149_agent_system_tools.sql](149_agent_system_tools.sql) and [150_agent_artifacts.sql](150_agent_artifacts.sql) before deploying Studio's session tool seed. The first expands the runtime grant catalog. The second stores generated files under the assistant message that owns them. With separate database logins, grant the worker SELECT and INSERT on `marie_runtime.agent_artifact` and grant Studio SELECT. Keep the existing catalog execution grants. After publishing the new bindings, use the current migrations for repairs. Replaying the older web-only constraint rejects session bindings.

### Blackboard starts

Apply [151_blackboard_target.sql](151_blackboard_target.sql) after the event registry and install Studio migration `20261231_blackboard_definitions` in the same database before publishing boards. Upgrade the event dispatcher, schedule sensor worker, agent executor and Studio workers together. For separate trusted worker logins, allow reading the Studio board definitions and releases, inserting board requests and reading their conflict keys and case IDs. Keep the usual registration, delivery and sensor access. The existing private board matcher uses its own rollout flag.
