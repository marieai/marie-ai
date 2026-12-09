---
sidebar_position: 12
---

# Shared runtime storage

Marie-AI and Studio share the following records in PostgreSQL.

| Schema | Records |
| --- | --- |
| `marie_runtime` | Users, roles, scopes, memberships, API keys, federated identity links, HITL requests, responses, notifications and metrics, organization, tenant hierarchy, registered Git repositories, Git provider connections, complete discovery snapshots, fabric/gateway definitions and storage connections. |
| `marie_scheduler` | Jobs, DAGs, execution leases, KB catalog and current indexed output. |
| `marie_studio` | Studio application records, browser sessions, workspace bindings and UI state. |

Organization and tenant IDs remain the same in both systems. Studio manages these
records through its existing UI and Prisma delegates, mapped to `marie_runtime`.
The backend SQL bundle owns their physical definitions. Shared table/type models
are externally managed in Prisma, so future Studio diffs do not recreate them.

These are schemas within one database. Moving tables does not replicate identities
between different databases. Consumers must use the same control-plane registry.
Existing workspace checkouts, executor path mounts and fabric bindings continue to
resolve execution in each environment.

## Identity and human review

For a fresh installation, start the Marie-AI scheduler first to create the shared
tables. Then initialize Studio against the same database. Studio issues keys
and records votes through its existing APIs. Its Prisma client reads and writes
the shared rows.

For an existing installation, stop the gateway, Studio and executors that write
reviews before starting the new revision. If organization, tenant or repository
tables still live in Studio, run the platform transfer described below first.
Run the identity and review transfer **before starting the new scheduler**.

```bash
psql -X -v ON_ERROR_STOP=1 -f tools/runtime/shared-identity-hitl-handoff.sql
```

The transaction moves the tables and enums in place, including review history
and its sequences. Incoming foreign keys follow the existing object IDs. It
removes the old empty scheduler HITL tables. If those tables contain records in
their older format, or both schemas already contain an identity table, the
transaction rolls back and names the conflict. Preserve both copies for
reconciliation. The scheduler can start independently and will not inspect
another application's private schema to discover untransferred records.

Start the gateway with the matching SQL bundle and configure HITL workers with
the same database. Run the Studio setup preflight before resuming writers.
A review completed through Studio should append one native event, and disabling
a key or membership should revoke the corresponding grant on its next use.

### PostgreSQL roles

A fresh installation creates objects under the schema installer’s role.
Deployments with separate database roles must grant schema usage and the table
or column privileges required by each client. On handoff, existing table grants
move with each table. A role that inserts review responses or notifications also
needs usage on the corresponding sequences. The review trigger publishes the
completion under its owner so the reviewer does not need event-log write access.

For a dedicated event credential reader, replace `event_reader` with the
deployment role. The grant only exposes the identity columns used for bearer
resolution.

```sql
GRANT USAGE ON SCHEMA marie_runtime TO event_reader;
GRANT SELECT (id, is_active) ON marie_runtime."user" TO event_reader;
GRANT SELECT (id, key_hash, enabled, key_type, user_id, organization_id)
    ON marie_runtime.api_key TO event_reader;
GRANT SELECT (organization_id, user_id, status)
    ON marie_runtime.organization_membership TO event_reader;
GRANT SELECT ON marie_runtime.event_access_grant,
    marie_runtime.event_access_source, marie_runtime.event_credential_binding TO event_reader;
```

## Existing platform installations

The transfer file is `tools/runtime/shared-platform-handoff.sql` in Marie-AI.
It moves the three tables and their shared enum types in place, preserving IDs,
table/type identities, foreign keys, organization settings and tenant hierarchy.
Repository visibility changes to the existing runtime visibility type; Studio's
visibility type remains available for its other application records.

1. Stop Studio API and the gateway, and allow active repository/datasource writers
   to finish. Preserve the database using the normal backup procedure.
2. Check Studio migration history before changing enum ownership. The prepared
   `20261109_code_repository_type` migration targets the legacy Studio enum. If it
   is pending, either apply it through the existing migration process before the
   transfer, or reconcile that single migration afterward as described below.
   Do not edit already applied migration files or blindly replay old Studio SQL
   after the shared enums have moved.
3. Run the entire transfer file against the same database used by both services.
   For an existing configured `psql` connection, from the Marie-AI checkout:

   ```bash
   psql -v ON_ERROR_STOP=1 -f tools/runtime/shared-platform-handoff.sql
   ```

4. Verify that each shared table now exists only in `marie_runtime`:

   ```sql
   SELECT n.nspname AS schema_name, c.relname AS table_name, c.oid
   FROM pg_class c
   JOIN pg_namespace n ON n.oid = c.relnamespace
   WHERE n.nspname IN ('marie_studio', 'marie_runtime')
     AND c.relname IN ('organization', 'tenant', 'git_repositories')
     AND c.relkind = 'r'
   ORDER BY c.relname, n.nspname;
   ```

   Expect exactly three runtime rows. The OIDs must match the pre-transfer table
   OIDs. Incoming Studio foreign keys and dependent views follow the moved objects.
5. Deploy the complete matching backend SQL bundle, including
   `102_shared_platform_registry.sql` and `103_kb_code_navigation.sql`, to the SQL
   directory the gateway actually uses. Normal scheduler startup installs/replays
   it. Run the explicit handoffs before starting the new gateway.
6. Regenerate and build Studio's database package before starting Studio API:

   ```bash
   pnpm --filter @marie/db exec prisma generate
   pnpm --filter @marie/db build
   ```

7. Restart the matching gateway and Studio API. Extraction and KB executors only
   need reloading if their deployed source includes changed registry readers.

The transfer uses one transaction and rejects partial catalogs, populated runtime
duplicates and unexpected private dependencies. It can replace known empty runtime
bootstrap tables with the existing legacy objects; unknown dependencies cause
rollback rather than cascading deletion. If it fails, resolve the stated conflict
before retrying. Do not delete populated catalogs to get past the guard.

This operation moves only organization, tenant and repository registration. It does
not move KB catalog data. If a legacy Studio KB catalog also needs transfer, run
the separate [KB ownership handoff](scheduler-database-upgrades.md) after this
shared-platform handoff; that procedure now reads tenant authority from runtime.

## Pending code-repository enum migration

The transfer adds the `code` value to the same repository asset enum while retaining
its identity. If `20261109_code_repository_type` was not already recorded as applied,
verify that its complete effect is present:

```sql
SELECT 'code'::marie_runtime.repository_asset_type;
```

After verifying this and the transfer, an operator using Prisma migration history
can record the equivalent completed change from Studio's database package:

```bash
pnpm --filter @marie/db exec prisma migrate resolve --applied 20261109_code_repository_type
```

This updates migration bookkeeping; it does not run the old statement against the
removed Studio enum. Do this only for the exact pending migration whose full
effect has been verified. Other historical migration differences require their
own reconciliation. The transfer itself does not alter Prisma's migration ledger.

## Fresh installations and validation

For standalone Marie-AI, numbered SQL installs runtime registry 093 followed by
the final shared layout 102 without requiring Studio tables. If provisioning Studio
from its historical migration chain, finish that chain and the shared-platform
handoff before starting either application's writers. Run the identity and HITL transfer before starting the new scheduler if that chain created legacy identity or review tables. Current Studio models use the shared objects.

Disposable PostgreSQL checks cover repeat installation, transfer/replay, foreign
keys, hierarchy, enum identity, duplicate rejection and rollback. An isolated
generated Prisma client checks both directions of shared reads/writes. Tenant
rename/reparent regressions exercise the actual router against shared tables and
verify that a descendant failure rolls back the parent update.

## Provider connection upgrade

The provider connection handoff and repository discovery workflow are described in
[Connect repository providers](./repository-provider-connections.md). Apply that
separate handoff before starting services from the provider-connection revision.
