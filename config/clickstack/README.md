# ClickStack - Observability Stack for Marie AI

For Studio and saved-agent ingestion, provision the [private OTLP Collector and restricted accounts](../clickhouse/workspace-isolation/README.md#collector-only-ingestion) before switching producers.

ClickStack provides logs, traces, and metrics collection using OpenTelemetry and ClickHouse.

## Architecture

```text
Agent, Studio, gateway → OTel Collector (4317 gRPC or 4318 HTTP) → Vector
                                                                   ├─ application → telemetry.spans
                                                                   └─ diagnostics → platform_telemetry.spans
Logs and metrics → same Collector → platform or application tables
HyperDX and Studio → authorized reads from telemetry
```

Restrict both ports and the Compose network to trusted services. The Collector trusts application markers set by Studio and the executor. Use authenticated Studio intake for external submissions. Migrate clients using the former HyperDX ports 4327/4328 according to their purpose. The all-in-one profile also stops publishing the HyperDX Fluentd port. Convert any remaining Fluentd input to OTLP before cutover.

## Directory Structure

```
config/
├── clickhouse/
│   └── init-clickhouse.sql    # Bootstrap: users + schema (runs on container init)
└── clickstack/
    ├── README.md              # This file
    ├── otel-collector-config.yml   # OTel Collector configuration
    ├── log-collector-config.yml    # Docker file reader in the same Collector
    └── schema/
        └── observability.sql       # OTel table definitions (reference)
```

## Quick Start

```bash
cd ~/dev/marieai/marie-ai

# Create network (if not exists)
docker network create --driver=bridge marie_default 2>/dev/null || true

# Start ClickHouse (includes bootstrap)
# NOTE: --project-directory . is REQUIRED because the compose file lives in
# Dockerfiles/ but volume mounts use paths relative to the repo root.
# Without it, Docker creates empty directories instead of mounting files.
docker compose --env-file ./config/.env.dev \
  -f ./Dockerfiles/docker-compose.clickhouse.yml \
  --project-directory . up -d

# Provision the accounts per the operator procedure before starting the Collector.
# Supply Collector and Vector credentials from the operator procedure and HYPERDX_CLICKHOUSE_PASSWORD.
bash config/clickhouse/workspace-isolation/prepare-collector.sh

# Start ClickStack
docker compose --env-file ./config/.env.dev \
  -f ./Dockerfiles/docker-compose.clickstack.yml \
  --project-directory . up -d

# Verify services
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
```

## Full Prompt Trace Payloads

Runtime Fabric LLM dispatch spans intentionally store full prompt and completion
payloads in OpenInference `input.value` and `output.value` attributes. The local
collector is tuned for those larger spans:

- OTLP gRPC receive messages up to 128 MiB.
- The Collector forwards trace requests to Vector without rebatching.
- The Marie Python SDK defaults trace export batches to 32 spans.

Override the SDK batch size only when you know the average prompt size:

```bash
OTEL_BSP_MAX_EXPORT_BATCH_SIZE=16
MARIE_OTEL_GRPC_MAX_MESSAGE_BYTES=134217728
```

## Connection Credentials

### ClickHouse

| Setting | Value |
|---------|-------|
| Host | `localhost` (external) / `marie-clickhouse` (Docker) |
| HTTP Port | `8123` |
| Native Port | `9000` |
| Database | `telemetry` |
| Studio application user | `studio_telemetry` |
| HyperDX reader | `hyperdx_telemetry` |
| Diagnostics database | `platform_telemetry` for operators only |

**JDBC URL:**
```
jdbc:clickhouse://localhost:8123/telemetry
```

**CLI:**
```bash
docker exec -it marie-clickhouse clickhouse-client --user studio_telemetry --database telemetry --password
```

### HyperDX UI

| Setting | Value |
|---------|-------|
| URL | http://localhost:8080 |
| First administrator | `HYPERDX_ADMIN_EMAIL` and `HYPERDX_ADMIN_PASSWORD` in the Marie-AI deployment environment |

Compose registers the first team with these credentials, or signs in to the existing account. It verifies the account’s personal key against the alerts and sources APIs and publishes it with the API URL to `/mnt/data/marie-ai/security/hyperdx/studio/.env`. Studio reads this file on the next connection check. Rerunning the job also picks up a rotated personal key. If both admin settings are empty, register in the UI and supply the personal key in Studio’s environment.

Set `HYPERDX_SECURITY_DIR` to a separate absolute directory for each deployment that shares a host. The default is `${DATA_DIR:-/mnt/data/marie-ai}/security/hyperdx`. Its `studio/` directory is private (0700) and the file inside is mode 0600. For a host API running under a different UID, pre-create `studio/` as that user or set `HYPERDX_STUDIO_UID`. On a remote Studio host, deliver the file to the equivalent private directory using your deployment’s secret distribution and set `HYPERDX_API_URL` to the same reachable endpoint on both sides.

To publish from an existing local deployment, run this from the checkout root using its Marie-AI environment file. The command reuses the running HyperDX container’s Compose project.

```bash
docker compose --project-directory . --env-file /mnt/data/marie-ai/config/.env \
  -p "$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project" }}' marie-hyperdx)" \
  -f ./Dockerfiles/docker-compose.clickstack.yml run --rm --no-deps hyperdx-init
```

## OTel Tables

| Table | Description |
|-------|-------------|
| `telemetry.logs` | Authenticated application logs |
| `telemetry.spans` | Distributed traces and spans |
| `telemetry.metrics_gauge` | Point-in-time metric values |
| `telemetry.metrics_sum` | Cumulative/delta counters |
| `telemetry.metrics_histogram` | Histogram distributions |
| `telemetry.metrics_exponential_histogram` | High-cardinality histograms |
| `telemetry.metrics_summary` | Summary statistics |
| `telemetry.error_logs` | Materialized view: ERROR/FATAL logs |
| `telemetry.error_spans` | Materialized view: Failed spans |

## Useful Queries

### Recent Errors
```sql
SELECT * FROM telemetry.error_logs
ORDER BY Timestamp DESC
LIMIT 100;
```

### Error Count by Service (Last Hour)
```sql
SELECT ServiceName, count() as error_count
FROM telemetry.error_logs
WHERE Timestamp > now() - INTERVAL 1 HOUR
GROUP BY ServiceName
ORDER BY error_count DESC;
```

### Slowest Traces (Last Hour)
```sql
SELECT ServiceName, SpanName, TraceId, Duration/1000000 as duration_ms
FROM telemetry.spans
WHERE Timestamp > now() - INTERVAL 1 HOUR
ORDER BY Duration DESC
LIMIT 20;
```

### Gateway Request Latency
```sql
SELECT
  toStartOfMinute(TimeUnix) as minute,
  sum(Count) as requests,
  avg(Sum / Count) * 1000 as avg_latency_ms
FROM platform_telemetry.metrics_histogram
WHERE MetricName = 'marie_gateway_request_seconds'
  AND TimeUnix > now() - INTERVAL 1 HOUR
GROUP BY minute
ORDER BY minute DESC;
```

### Executor Slot Utilization
```sql
SELECT
  Attributes['executor'] as executor,
  max(Value) as capacity
FROM platform_telemetry.metrics_gauge
WHERE MetricName = 'marie_executor_slot_capacity'
  AND TimeUnix > now() - INTERVAL 5 MINUTE
GROUP BY executor;
```

## Configuring Marie-AI Gateway

Enable metrics export in your gateway config:

```yaml
jtype: MarieGateway
with:
  metrics: true
  metrics_exporter_host: localhost  # or marie-otel-collector in Docker
  metrics_exporter_port: 4317

  tracing: true
  traces_exporter_host: localhost
  traces_exporter_port: 4317
```

Or via environment variables:
```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
export OTEL_SERVICE_NAME=marie-gateway
```

## Ports Reference

| Service | Port | Purpose |
|---------|------|---------|
| ClickHouse HTTP | 8123 | Query interface, JDBC |
| ClickHouse Native | 9000 | CLI client, high-perf |
| ClickHouse MySQL | 9004 | MySQL wire protocol |
| OTel Collector gRPC | 4317 | OTLP metric/trace ingestion |
| OTel Collector HTTP | 4318 | OTLP HTTP endpoint |
| HyperDX UI | 8080 | Web dashboard |
| OTel Health | 13133 | Health check endpoint |

## Troubleshooting

### No metrics in ClickHouse
```bash
# 1. Check gateway has metrics enabled
grep -E "metrics|exporter" config/service/gateway.yml

# 2. Check OTel collector is receiving data
docker logs marie-otel-collector 2>&1 | tail -10

# 3. Verify recent records as an operator
clickhouse-client --query "SELECT max(TimeUnix) FROM platform_telemetry.metrics_gauge"
```

### Authentication failed

Verify the dedicated service account and its deployed credential. Reserve the system account for provisioning. The container entrypoint owns that identity. The initialization SQL does not elevate a limited SQL user; an old limited account cannot grant itself new privileges. Fresh storage must be initialized with the configured system identity. Preserve application/provider configuration when replacing telemetry storage.

### Reset ClickHouse (WARNING: deletes all data)
```bash
docker compose -f ./Dockerfiles/docker-compose.clickhouse.yml down --volumes
docker volume rm marie.clickhouse_data marie.clickhouse_logs 2>/dev/null
docker compose --env-file ./config/.env.dev \
  -f ./Dockerfiles/docker-compose.clickhouse.yml \
  --project-directory . up -d
```

## Data Retention

Retention is declared in `config/clickhouse/workspace-isolation/schema.sql` (raw signals 30 days, annotations 90 days, event counts 7 days). Change the reviewed schema and regenerate/qualify its manifest before altering deployed tenant tables. Ad hoc DDL can invalidate scoped-reader readiness.

## Related Files

- `Dockerfiles/docker-compose.clickhouse.yml` - ClickHouse container
- `Dockerfiles/docker-compose.clickstack.yml` - HyperDX + OTel Collector
- `config/.env.dev` - Environment variables (credentials)
- `config/clickhouse/init-clickhouse.sql` - Bootstrap script

## Fresh telemetry cutover

The canonical store is `telemetry`; `workspace_query` contains scoped INVOKER views. `marie` holds private system projections/pricing. The separate `query` namespace is the existing administrator-only shared SQL interface. These are namespaces on the same ClickHouse server, not additional database services. Do not create a Project hierarchy or treat legacy project attributes as trusted workspace identity.

Compose initialization and the existing `clickhouse-query-schema` service install the canonical schema and private system objects. The collector uses explicit canonical table names with schema creation disabled. Run schema updates before changing/restarting ingestion. The schema service reuses existing system credentials; the dictionary's server-side named collection reuses them internally, without another password setting.

Already persisted HyperDX sources do not follow new defaults automatically. After installing the schema, run Studio's `packages/api/src/operator/cutover-telemetry.ts --connection UUID` using its existing operator environment. It preserves source IDs/connections and policy records while updating supported legacy source mappings, then updates a stored Studio `otel` database setting to `telemetry`. Restart the API to clear cached settings. Inspect unsupported custom source mappings manually.

Do not drop `otel` until all writers, Studio readers and persisted provider sources have been retargeted and positively exercised, including actual alert evaluation and an isolated callback. `DROP DATABASE otel` is the final retirement step, not schema installation. Never drop HyperDX's state store, Studio Postgres, destinations or policies as part of fresh telemetry. Trusted tenant ingress and tenant activation remain separate release gates.

## Forward HyperDX notifications to M3 Forge

The ClickStack and all-in-one Compose services preload a small adapter in the HyperDX 2.49.0 alert worker. It adds the M3 Forge system webhook to each notification in the configured HyperDX team. The adapter preserves per-alert destinations, respects silences and leaves saved rules unchanged. It checks the exact deployment URL, the webhook name derived from the callback secret and the absence of extra query parameters. It never forwards to a different team’s target.

- Set the same `MARIE_ALERT_CALLBACK_URL` in Studio and HyperDX. The local Compose default is `http://marie-studio:3500/api/alert-callbacks`. Use HTTPS for remote callbacks. A different private host also needs permission in HyperDX’s webhook hostname allowlist.
- Apply the Studio webhook event migration and recreate the HyperDX service. Complete Studio setup or restore the system webhook from Settings → Integrations. Studio registers it through the HyperDX API using the deployment credentials. Each independent HyperDX team needs its own registration.
- For Helm, enable HyperDX, pin `hyperdx.image.tag` to `2.49.0`, ensure any image digest matches that version and set `hyperdx.config.systemWebhookUrl` to Studio’s callback URL. An empty URL leaves the worker unchanged. Earlier AppImage pins require an image upgrade before enabling this adapter.
- Check the registration in Studio System Health and confirm a delivery from an independently created HyperDX rule in the administrator delivery log. Registration alone cannot establish that the correct worker is running. External installations without this adapter need to attach the webhook explicitly.
- Run `sh config/clickstack/test-system-webhook.sh` from the Marie AI checkout. The test runs the pinned worker’s real notification renderer with a recording dispatcher and networking disabled. Revalidate its internal module paths, channel model and dispatcher before upgrading HyperDX.
