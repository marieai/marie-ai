# Gateway credentials

The gateway checks a bearer against `marie_runtime.api_key` on every request. The registry stores a SHA-256 digest and a display prefix. An API key has one identity. Switching the active workspace in M3Forge does not move an issued key.

| Credential | Issuer | Authority |
| --- | --- | --- |
| Personal | M3Forge editor or admin | Submit as the current member of one workspace |
| Integration such as gen5 | Workspace admin | Submit for a service principal with `jobs:submit` in one workspace |
| M3Forge | Workspace activation | Submit for a verified active editor or admin with `studio:submit` |
| Deployment | Database operator | Only the assigned infrastructure permissions and fabrics |

## Start the gateway before M3Forge

The gateway can start with an empty key registry. M3Forge needs an infrastructure credential when it connects. An operator can create that first credential before either process starts. No account, organization or workspace is required.

1. Create an empty PostgreSQL database with pgvector available. Use a trusted host with Marie AI, the CLI and the matching SQL bundle installed. The database role needs permission to install the scheduler schema and its extensions. Set `MARIE_PSQL_DIR` if the bundle is mounted separately.

   The CLI uses the same `config/.env` as `marie server` under `MARIE_DEFAULT_MOUNT` (the Marie AI project root by default). It reads `POSTGRES_HOSTNAME`, `POSTGRES_USER` and `POSTGRES_PASSWORD`. The shipped gateway profile uses port `5432` and database `postgres`. For a custom profile, match `POSTGRES_PORT` and `POSTGRES_DB` to the scheduler database. The CLI also recognizes `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` and `PGPASSWORD`. Shell settings take precedence over the file. Within each source, the `PG*` name takes precedence.

2. Run this once from the activated Marie AI environment. Use the gateway’s fabric ID if it differs from `default`.

   ```bash
   marie gateway-key --bootstrap
   ```

   The command installs the gateway SQL bundle if needed and prepares three owner-only files in a private directory. The default layout is

   ```text
   /mnt/data/marie-ai/security/m3forge/   0700
   ├── gateway-token                     0600
   ├── workspace-key-secret              0600
   └── event-webhook-master-key          0600
   ```

   * `gateway-token` holds the first deployment token. The M3Forge API uses it for infrastructure calls. PostgreSQL stores the digest and display prefix. The token grants `gateway:service` and `runtime-observability` for the selected fabric. It cannot submit jobs.
   * `workspace-key-secret` holds 32 random bytes encoded as hex. M3Forge uses this file to derive workspace submission keys. Keep it private to the API and seed processes. Avoid mounting the entire data directory into unrelated containers.

   * `event-webhook-master-key` protects per-registration signing secrets. The Studio API, gateway, delivery workers and trusted event CLI must use the same key. The default works automatically on a shared host with the same service user. For separate hosts, mount just this file at an absolute `MARIE_EVENT_WEBHOOK_MASTER_KEY_FILE` path owned by the service user with mode `0400` or `0600`. An explicit `MARIE_EVENT_WEBHOOK_MASTER_KEY` takes precedence. Either override skips automatic file creation.

   Set `DATA_DIR` to change the data root or `M3FORGE_SECURITY_DIR` to select an absolute credential directory. Use the same settings for bootstrap and local development. An explicit `--bootstrap FILE` overrides the gateway token path only. `WORKSPACE_KEY_SECRET_FILE` overrides the signing file path. If `WORKSPACE_KEY_SECRET` is already set, the command skips signing file creation. A valid existing signing file is reused. Bootstrap refuses to overwrite a token file or issue a second deployment credential, even if the first was disabled.

   Use `--fabric ID` for a fabric other than `default` or `--env-file /mnt/data/marie-ai/config/.env` for a specific database settings file. Without the CLI package, use `python -m marie.auth.provision --bootstrap`.

3. Start the gateway with database authentication. Keep the database connection settings and omit the entire `with.auth.keys` list. The gateway rejects mixed profiles and never imports YAML keys.

   ```yaml
   with:
     auth:
       provider: database
   ```

4. Store the token in the M3Forge API secret provider under `MARIE_GATEWAY_API_KEY`. With the environment provider on the same host, run this in the M3Forge API launch shell before starting M3Forge.

   ```bash
   export MARIE_GATEWAY_API_KEY="$(cat "${M3FORGE_SECURITY_DIR:-${DATA_DIR:-/mnt/data/marie-ai}/security/m3forge}/gateway-token")"
   ```

   For local development under the same user, M3Forge automatically picks up the default signing file when no signing secret is configured. For production, securely mount the bootstrap signing file on every M3Forge API and seed host. Set `WORKSPACE_KEY_SECRET_FILE` to its absolute path on those hosts. Use a regular file owned by the service user with mode `0600` or `0400`. Production never creates a missing file. M3Forge checks `WORKSPACE_KEY_SECRET` first, then the explicitly configured file, then a private `JWT_ACCESS_SECRET` of at least 32 bytes. Keep the signing source stable across restarts and replicas.

   Start M3Forge and enter **MARIE_GATEWAY_API_KEY** in **Gateway credential** during setup. Only the gateway token belongs in that secret reference.

5. Activate the workspace. M3Forge creates its own submission key and service principal automatically. For gen5, select the workspace and open **Settings → API keys → Generate API key**. Check **Service key for an integration**, enter its name and save the one-time value in the application’s secret manager.

## Start standalone executors

For a `marie server` Flow such as AgentExecutor, put the provider at the top level of the executor profile.

```yaml
auth:
  provider: database
```

Keep the existing `scheduler.psql` connection pointed at the gateway registry. The launcher also accepts `with.job_scheduler_kwargs` when `scheduler.psql` is absent. A worker can start without loading a local API key or opening an authentication pool. If a local handler checks a bearer, it queries `marie_runtime.resolve_gateway_key` with the token digest. Grant the executor database role access to that resolver and its underlying tables for those checks.

The public gateway still authenticates job submissions. Keep the M3Forge credential files on the API and seed hosts. Standalone profiles using only `auth.keys` continue to work. Mixing `provider: database` with `keys` fails at startup.

## Troubleshoot setup and rotate credentials

If setup reports a missing resolver, verify the target database and the installed SQL bundle. Bootstrap leaves existing databases with an older schema untouched. Never reset a running database to enable authentication.

```sql
SELECT to_regprocedure('marie_runtime.resolve_workspace_key(text)'),
       to_regprocedure('marie_runtime.resolve_gateway_key(text)');
```

For separate database roles, allow the trusted gateway role to execute both functions and read their source tables, workspace memberships and planner routes. Both functions use invoker rights.

To enroll an additional infrastructure credential or rotate a lost token, supply a new random Marie service token from a secret manager in the named environment variable.

```bash
marie gateway-key --name m3forge-infrastructure-2 \
  --token-env NEW_GATEWAY_TOKEN --scope gateway:service \
  --scope runtime-observability --fabric default
```

Switch the M3Forge secret to the new token and verify connectivity. Disable the old credential by its returned ID with a parameterized update of `enabled=false` restricted to `key_type='deployment'`. Repeating enrollment cannot change grants or undo a revocation. Assign `runtime-routing-admin` only to routing operators. Assign `event-management` and `job:cancel` only to trusted delegation services that need those operations. Supply each fabric with its own `--fabric`.

M3Forge uses HMAC with a distinct purpose, organization ID, workspace ID and random key ID to reproduce its own submission token. Changing the signing secret invalidates managed tokens. Personal and integration keys are independent. Reactivating an archived workspace preserves disabled keys. Integration keys remain active when their creator leaves, subject to the service grant and workspace status.

## Verify job submission

Use the existing `POST /api/v1/invoke` endpoint with `Authorization: Bearer <workspace token>`. Send the existing planner name and input. The following example assumes that the named planner is available on this fabric.

```json
{
  "parameters": {
    "invoke_action": {
      "action_type": "command",
      "command": "job",
      "action": "submit",
      "name": "extract",
      "metadata": {
        "planner": "extract",
        "project_id": "claims",
        "ref_type": "invoice",
        "ref_id": "test-001"
      }
    }
  }
}
```

Check `parameters.status` and `parameters.job_id`. A successful submission confirms admission. Check the run separately for completion. The gateway writes the resolved organization, workspace, key ID and actor or service principal into job metadata. It discards the bearer. JSON planners require one matching published route for the workspace and fabric. Compiled planners remain deployment resources. Agent turns, repository management, KB workflows and privileged executor overrides require M3Forge delegation.

A 401 indicates an unrecognized, disabled or revoked credential. Check workspace status, active membership for personal keys, and current service grants. A 403 can indicate an unexpected workspace or user selector, a deployment key used for submission, an unavailable planner route or insufficient grants. A 503 during key lookup calls for checking the database connection, lookup functions and grants. Never put tokens into URLs, job metadata or logs.
