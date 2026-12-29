# Prepare organization telemetry isolation

This remains a **non-admitted foundation**, not a switch to enable SaaS telemetry. The fresh-install cutover now routes the collector and system readers to canonical `telemetry` storage; the existing Compose topology and administrator explorer remain. No historical rows are copied. Retained-data deployments still need a separate historical cutover. No Project entity is introduced.

`schema.sql` creates 15 physical targets, seven explicit-target materialized views and 16 INVOKER views in `workspace_query`. Organization is the tenant boundary. Verified rows require a canonical non-nil organization UUID and identity version 1; workspace metadata is optional (`''`), and a nonempty workspace must also be a canonical non-nil UUID. All 15 independently stored targets enforce this invariant. Replacement and aggregation keys retain organization/workspace/state/version. Missing ownership defaults to unattributed. Ownership columns are deliberately **not** materialized from caller-supplied OTLP attributes. Only an authenticated writer with verified per-item lineage may insert verified rows; the writer must verify a supplied workspace belongs to the organization.

The two application databases are `telemetry` and `workspace_query`. System-only pricing, capacity and compatibility projections also live in `telemetry`; the manifest excludes their exact names from the tenant fingerprint, and never grants them to workspace principals. Shared administrator DEFINER views live in `workspace_query` with `shared_` names, outside workspace grants. Unknown objects and changed public columns/expressions still fail schema verification.

`telemetry.spans` replaces `otel.otel_traces`: each row is a span, and `TraceId` groups spans into a trace. `workspace_query.traces` exposes root spans. The scoped `telemetry.spans_trace_id_ts` table/MV and `workspace_query.trace_id_ts` view retain trace time bounds for the same 30-day lifetime as spans. Time bounds can have multiple batch rows; use `min(Start)` and `max(End)` per scope/TraceId for the complete interval.

The physical targets cover spans, logs, all five metric families, annotations, observed model names, errors, events, event counts and job events. Capacity and legacy/custom pricing remain operator-only. The span views expose recorded costs only; public/scoped price fallback parity remains an admission gate. No private dictionary privileges are granted.

## Prepare schema and a reader

Use the deployment's existing operator schema job/client against a rehearsed disposable environment first. Do not substitute the general application account for the operator capability. For a fresh installation, install `schema.sql` and `../telemetry-system.sql` through the existing schema job before coordinated collector/application/provider cutover. Do not drop legacy storage until those consumers are verified. `schema-manifest.json` is the pinned engine's reviewed canonical DDL; differences block provisioning rather than silently updating that manifest. `manifest.json` is the explicit table-column/view grant inventory. Schema upgrades must update both through reviewed fixture evidence.

`provision.py` uses the existing `CLICKHOUSE_URL`, `CLICKHOUSE_USER` and `CLICKHOUSE_PASSWORD` operator environment. It never loads dotenv files. It takes an existing organization UUID, an optional workspace UUID and an ownership revision. Omit `--workspace` for the organization reader, including all verified rows in its organization regardless of workspace association. An explicit `--workspace` retains the narrower legacy workspace reader. The control plane must verify organization membership and any workspace association before invoking it; ClickHouse cannot query the Studio ownership database. These are operator task inputs, not new tenant connection settings.

```bash
python config/clickhouse/workspace-isolation/provision.py prepare \
  --organization "$ORGANIZATION_ID" --revision 1 \
  < "$READER_SECRET_FILE"
```

Generate a random secret of at least 32 bytes in the existing secret manager; supply its value through stdin, never SQL/command arguments or browser fields. The tool stores only its SHA256 authentication hash in ClickHouse. It does not print the password or create another Compose file. Store the server-side secret reference in Studio's prepared reader binding, initially `pending`.

Organization principals are `orgq_` plus the first 32 hex characters of SHA256(`organizationId/revision`). Explicit workspace principals retain `wsq_` plus SHA256(`organizationId/workspaceId/revision`) with the same truncation. Organization policies restrict organization/state/version; workspace policies additionally restrict workspace. Both use the existing limits, private-data denials and two databases.

Preparation suspends an existing revision first, revokes grants and roles, drains its queries, installs explicit column grants and both permissive/read and restrictive/scope policies, and verifies canonical DDL, roles, direct settings, profiles, quotas and grants. It leaves the user at `HOST NONE`. A failed preparation leaves it unreachable; the application never substitutes a global reader. Use a new revision/principal for rotation or ownership changes; do not recycle principals across scopes.

`activate` repeats preparation and verification, then permits network authentication. This is an **operator reader activation**, not permission to publish an active Studio binding. Only after authenticated ingress, every consumer, historical cutover and deployment qualification pass may the control plane publish a binding with an evidence digest and at most a five-minute verification lease. The continuous observer/onboarding/secret-rotation controller is not implemented by this one-shot operator task. Do not renew leases manually to bypass the release gates.

```bash
python config/clickhouse/workspace-isolation/provision.py verify \
  --organization "$ORGANIZATION_ID" --revision 1
python config/clickhouse/workspace-isolation/provision.py suspend \
  --organization "$ORGANIZATION_ID" --revision 1
```

`verify` inspects metadata; it does not renew admission or repair drift. An observer must suspend the Studio binding and invoke `suspend` on failure. Suspension blocks new connections, revokes privileges/roles and terminates queries. Queries can survive `DROP USER`, so suspension always drains the deterministic principal even when its user metadata is already absent. The CLI emits scope/revision/principal with `state: suspended` and `drained: true` only after synchronous draining succeeds. Matching Studio operator code requires that acknowledgement; an older helper without it fails closed and must be upgraded alongside Studio. Stop tenant admission first on rollback, suspend affected principals, then restore only the previous operator path. Do not drop prepared tables or copy unknown rows into a workspace as a rollback shortcut. Workspace/organization deletion must revoke principals and preserve revision/reference reservations before deleting ownership records; Studio's foreign key blocks silent orphaning/transfer. The current Studio registration path retains revoked records as tombstones; future purging must provide equivalent durable reservations.

## Collector-only ingestion

Both Studio and saved agents send OTLP to a private Collector. Keep port 4320 for the Studio API and 4321 for saved-agent traces. Only trusted server processes get these tokens. The [scoped Collector](../../../deploy/helm/charts/marie/charts/otel-collector/files/scoped.yaml) writes to seven non-persistent ClickHouse inputs. The [definer views](collector-writer.sql) derive physical ownership columns from each authenticated resource. Incomplete scope fails the destination constraint. An explicit empty workspace is valid for organization-only data.

The diagnostics Collector on 4317/4318 writes only to `platform_telemetry`. Treat all input on these ports as untrusted. It strips ownership claims from resource, instrumentation scope and primary record attributes. It cannot publish application data. This includes Docker output, gateway logs, request spans, host metrics and unscoped job notifications. Send user-facing SDK payloads through the authenticated Studio intake. Keep the worker token limited to scheduler-owned traces.

**Upgrade order matters.** Drain old producers, pause ingestion and restrict reads of historical mixed tables before applying the grants. Reapplying the preparation script revokes the old public writer role's inserts on `telemetry.*`. The seven new tables copy the canonical structure and retention without copying rows. Verify the retention schedule and existing table definitions. Only grant `marie_platform_reader` to a separate operator login. Never assign it to a shared reader, Studio or HyperDX. Keep the operator login out of Studio connection settings, Query Explorer and alert providers.

### Provision the accounts

1. Apply the canonical schema and system projections first. Supply three independent random passwords from the operator secret store in `OTEL_PUBLIC_CLICKHOUSE_PASSWORD`, `OTEL_SCOPED_CLICKHOUSE_PASSWORD` and `STUDIO_CLICKHOUSE_PASSWORD`. When using HyperDX, also set a separate `HYPERDX_CLICKHOUSE_PASSWORD` to provision the read-only `hyperdx_telemetry` login. Run `bash config/clickhouse/workspace-isolation/prepare-collector.sh` from the Marie-AI checkout with the schema owner's configured ClickHouse client. Client arguments follow the script name. The script sends password hashes to ClickHouse. Reapplying it preserves passwords and any additional grants outside the explicit role revocation. Inspect existing accounts before reuse and rotate through your credential manager. Compare `SHOW CREATE TABLE` on each input and publication view against the canonical columns and projection before reusing them. Pause intake and recreate stale non-persistent inputs and their views after schema changes.
2. Verify the effective grants for `otel_public`, `otel_scoped` and `studio_telemetry` against [collector-roles.sql](collector-roles.sql) and [collector-writer.sql](collector-writer.sql). Use the first two only in the appropriate Collector. Give Studio's system query client the third account via `CLICKHOUSE_USER` and `CLICKHOUSE_PASSWORD`. Remove embedded operator credentials from `CLICKHOUSE_URL`, which take precedence. Keep tenant reader and operator credentials separate. The Studio account retains system reads, annotations and pricing. It must fail `CHECK GRANT INSERT ON telemetry.spans`, the analogous logs and metrics checks, and all checks against `marie_scoped_ingest`.
3. Update saved HyperDX connections to use `hyperdx_telemetry` before restarting alerts. Compose and Helm defaults affect newly registered connections only. For Helm set `hyperdx.clickhouse.password` through the deployment secret mechanism. Rotate the old shared credentials. Check every application login, including SQL readers, for inherited roles or views that expose the operator database.
4. Generate independent high-entropy `OTEL_STUDIO_TOKEN` and `OTEL_AGENT_TOKEN` values. Supply both to the private Collector. Provide only the corresponding token to each producer. Use TLS for remote OTLP, restrict receiver access to the two services and protect the database network. Neither token belongs in a browser, sandbox guest, public SDK or project repository.

### Connect the Collectors

**Compose.** Combine [the overlay](../../../Dockerfiles/docker-compose.otel-scoped.yml) with your existing ClickStack or all-in-one command. Keep the same project name, working directory and protected environment. For ClickStack the command from the repository root is

```bash
docker compose --project-directory . \
  -f Dockerfiles/docker-compose.clickstack.yml \
  -f Dockerfiles/docker-compose.otel-scoped.yml \
  up -d otel-collector otel-scoped
```

For all-in-one substitute `docker-compose.allinone.yml` and enable `--profile observability`. Recreate HyperDX and the log reader with the updated profile. The diagnostics Collector publishes ports 4317 and 4318 on loopback by default. Migrate remote diagnostic senders through a protected TLS proxy before switching. Set `OTEL_BIND_ADDRESS` only for a restricted interface. These receivers have no bearer authentication. The private service publishes only loopback ports and reaches the published native ClickHouse port over the Docker host gateway. On Linux the host gateway cannot reach a ClickHouse port bound only to host loopback. In that case use a protected network address reachable from the isolated container and override `OTEL_SCOPED_CLICKHOUSE_ENDPOINT`. Keep database ports off public interfaces. For remote workers terminate TLS at a private reverse proxy on the Collector host.

**Helm.** Set `otel-collector.enabled` and `otel-collector.scoped.enabled` to true. Set `otel-collector.scoped.secretName` to an existing Secret with both OTLP tokens and the two Collector database passwords under the names above. Set `otel-collector.scoped.tlsSecretName` to a TLS Secret valid for `<release>-otel-collector-scoped` at its service DNS name. The chart mounts the certificate on both private listeners. The diagnostics Deployment reads `OTEL_PUBLIC_CLICKHOUSE_PASSWORD` and the scoped Deployment reads `OTEL_SCOPED_CLICKHOUSE_PASSWORD` from the same Secret. For example, in the same namespace as release `forge`, use `https://forge-otel-collector-scoped:4320` for Studio and `https://forge-otel-collector-scoped:4321` for the worker with matching certificate names. Install the issuer in the clients' trust stores. Restart the affected pods after secret rotation. The operator provisioning step is separate from the Helm schema job. Apply it before enabling either Collector, including with the AppImage profile. A diagnostics-only deployment must supply the `otel_public` password through `otel-collector.clickhouse.password`. Restrict access to the diagnostics service with network policy.

### Connect the producers

- Leave `OTEL_SDK_DISABLED` unset or false for Studio SDK spans. Set Studio API `OTEL_STUDIO_ENDPOINT` to the Collector origin, e.g. `http://127.0.0.1:4320` on the same host, and supply `OTEL_STUDIO_TOKEN`. The API appends the signal path. Set `OTEL_PLATFORM_TRACES_ENDPOINT` to the verified diagnostics gRPC endpoint, e.g. `http://127.0.0.1:4317` locally. Leave it unset until the destination is verified. Studio drops internal spans in that case. It never falls back to the legacy trace endpoint. Route separate service log and metric exporters to diagnostics only. Restart the API after configuring both routes.
- Set `MARIE_AGENT_TRACE_WRITER` to an absolute path to a worker-owned mode-0600 JSON file outside guest mounts. Its two required string fields are `url` (the HTTPS Collector origin or `http://127.0.0.1:4321` on the same host) and `token` (the worker bearer value). For a private issuer set optional `ca_file` to the CA bundle path in the worker JSON and configure `NODE_EXTRA_CA_CERTS` for Studio. Use mode 0400 for a Kubernetes Secret mounted as the worker identity. Enable tracing before starting AgentExecutor. The former database configuration is rejected. With no file configured, claimed spans are disabled. Unscoped instrumentation continues on the public Collector.
- Stop old direct writers during cutover. Run [retire-direct-writers.sh](retire-direct-writers.sh) as the owner after draining the old workers. This removes the obsolete publication view, disables the former agent login and revokes its grant. Set `RETIRED_STUDIO_USER` only for a dedicated login being decommissioned. It will be disabled and lose raw insert grants. If Studio previously used a shared operator account, leave this variable unset, switch Studio to `studio_telemetry` and rotate the old credential across its remaining consumers. Drain remaining sessions and retire the old worker credentials. Remove all system credentials from producer processes before admitting traffic.

### Check delivery

Submit synthetic logs, traces and metric points from two authorized workspaces. Compare resource identity with the four physical columns and check `workspace_query.spans` and `workspace_query.trace_id_ts`. Test forged labels through diagnostics OTLP and expect unattributed rows exclusively in `platform_telemetry`. Inspect `system.query_log` for the two Collector users. Reject rollout if any producer can write raw signal tables. Interrupt each Collector separately in staging and verify no fallback inserts.

Run the disposable test from the Studio checkout with Docker available. The test uses the sibling Marie-AI checkout or the path in `QUERY_EXPLORER_AI_CHECKOUT`. It starts isolated Collectors and ClickHouse and generates its own credentials and container log files.

```bash
cd packages/api
pnpm exec vitest run src/server/services/workspace-telemetry-ingest.test.ts \
  src/server/trpc/index.telemetry.test.ts src/telemetry/workspace-span-processor.test.ts
```

On the target installation, repeat the source-control poll with sampling enabled. Use a fresh trace ID from the operator query and pass it as the ClickHouse parameter `trace_id` to the application checks. Require zero rows for both application counts. Verify a fresh application workload and a log arrive in the opposite destination.

```sql
-- Operator session
SELECT TraceId FROM platform_telemetry.spans
WHERE SpanAttributes['rpc.method'] = 'sourceControl.getWorkspacesSyncStatus'
ORDER BY Timestamp DESC LIMIT 1;

-- Studio reader session
CHECK GRANT SELECT ON platform_telemetry.spans; -- 0
SELECT count() FROM telemetry.spans WHERE TraceId = {trace_id:String};
SELECT count() FROM telemetry.spans_trace_id_ts WHERE TraceId = {trace_id:String};
```

Keep historical mixed rows and their derived views, exports and caches restricted until reviewed. The new routing does not reclassify old records. Validate gateway metric and log alerts in the operator context before retiring old monitoring. Unverified job notifications remain operator-only until a runtime identity can prove ownership.

The scoped pipeline disables sending queues, automatic exporter retries and asynchronous ClickHouse inserts. Studio reports partial rejections and never replays a batch automatically. A lost reply can follow a successful insert. Metric families commit separately, so a failed mixed request can already have written some points. Reconcile before retrying. The agent retries connection establishment once and reports failed batches without replay. On failure pause intake or restore a previously verified Collector route. Do not restore direct writer grants.

## Verify locally

For retained canonical tables, pause verified writers and tenant admission, suspend/drain existing scoped readers, then apply `migrate-organization-scope.sql` with the operator client. Each table replaces its constraint in one metadata-only ALTER, supported by pinned ClickHouse 25.12. The migration is repeatable and preserves table UUIDs, parts and rows. It neither attributes historical records nor copies data. The same upgrade SQL is included in `schema.sql` and the Helm schema artifact. Apply the complete schema for deployment parity, verify the reviewed fingerprint, then re-prepare/authenticate readers before publishing bounded admission leases. Existing explicit workspace readers keep their identities and restrictive workspace predicates.

The tests use synthetic org A/workspaces A1,A2, organization-only rows in A/B, the legacy org B/workspace B1 reader, duplicate IDs and platform/unattributed rows on a pinned disposable ClickHouse 25.12.1.649 image. Upgrade tests preserve retained table UUIDs, active parts and rows across repeated constraint migration. No production credentials or payloads are read.

```bash
python -m pytest --confcutdir=tests/unit/clickhouse tests/unit/clickhouse -q
python -m pytest --confcutdir=tests/integration/clickhouse tests/integration/clickhouse -q
PYTHONPATH=packages/marie-instrumentation/src python -m pytest \
  --confcutdir=packages/marie-instrumentation/tests packages/marie-instrumentation/tests -q
```

The Python and Studio scope helpers propagate already-authorized identity inside trusted processes; they do not authenticate OTLP, baggage, queue messages or SDK attributes. They are not registered into the legacy writer path. Reserved claims are replaced when building a per-item snapshot, which must be captured before asynchronous queueing. Later untrusted span mutations still require validation/overwriting at authenticated ingress.

Still required before tenant exposure: G1 durable job lineage and authenticated ingress; point identity before metric aggregation; deployed collector/exporter routing with schema creation disabled (source and disposable actual-collector coverage now exist); all consumer/mutation/cache/export/SSE conversions; public/scoped price parity; deployment inventory and historical classification/cutover; continuous reconciliation, onboarding/deletion/rotation; cluster/restore and capacity/revocation qualification. Prepared tables and policy tests close none of these gates by themselves.

## Fresh system account and query performance

The official container entrypoint configures the designated system identity (`marie` by default) from existing deployment settings; fresh fixtures have no `default` login. Private pricing uses a server-side named collection that reuses that credential. Schema SQL cannot self-elevate an old limited SQL account. Existing volumes need an authorized identity/fresh-storage transition; do not discard Studio/HyperDX control-plane state with telemetry.

Native direct and INVOKER-view reads remain subject to the same base row policies. A database namespace on the same server is not another network hop. Keep view layers thin and verify index pruning/read volume and actual workload costs before replacing them with materialized storage or additional services.

The scoped profile pins `optimize_functions_to_subcolumns=0`: the pinned engine otherwise rewrites empty-string/map expressions to hidden subcolumns outside approved grants. Re-prepare existing profiles before verification; do not broaden column grants to bypass this check.
