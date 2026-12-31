#!/bin/sh
set -eu

: "${OTEL_PUBLIC_CLICKHOUSE_PASSWORD:?Missing collector credential}"
: "${VECTOR_PLATFORM_CLICKHOUSE_PASSWORD:?Missing Vector credential}"
: "${HYPERDX_CLICKHOUSE_PASSWORD:?Missing HyperDX credential}"
: "${STUDIO_CLICKHOUSE_PASSWORD:?Missing Studio credential}"

# Follow config/clickhouse/workspace-isolation/prepare-collector.sh. A retry
# must not change an existing password. Check the account before granting it.
create_account() {
    digest=$(printf '%s' "$2" | sha256sum | cut -d' ' -f1)
    printf "CREATE USER IF NOT EXISTS %s IDENTIFIED WITH sha256_hash BY '%s';\n" "$1" "$digest" |
        clickhouse-client --host "$CLICKHOUSE_HOST" --user "$CLICKHOUSE_USER" --multiquery
    CLICKHOUSE_PASSWORD="$2" clickhouse-client --host "$CLICKHOUSE_HOST" --user "$1" --query "SELECT 1" >/dev/null
}

create_account otel_public "$OTEL_PUBLIC_CLICKHOUSE_PASSWORD"
create_account vector_platform "$VECTOR_PLATFORM_CLICKHOUSE_PASSWORD"
create_account hyperdx_telemetry "$HYPERDX_CLICKHOUSE_PASSWORD"
create_account studio_telemetry "$STUDIO_CLICKHOUSE_PASSWORD"

clickhouse-client --host "$CLICKHOUSE_HOST" --user "$CLICKHOUSE_USER" --multiquery < /schema/collector-roles.sql
clickhouse-client --host "$CLICKHOUSE_HOST" --user "$CLICKHOUSE_USER" --multiquery <<'SQL'
GRANT INSERT ON platform_telemetry.spans TO vector_platform;
GRANT marie_collector_public TO otel_public;
GRANT marie_hyperdx_reader TO hyperdx_telemetry;
GRANT marie_studio_app TO studio_telemetry;
SQL
