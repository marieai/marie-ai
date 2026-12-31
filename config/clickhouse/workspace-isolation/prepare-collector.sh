#!/usr/bin/env bash
# Run with the ClickHouse operator's client configuration. Only hashes go to SQL.
set -euo pipefail
set +x
here=$(cd -- "$(dirname -- "$0")" && pwd)
: "${OTEL_SCOPED_CLICKHOUSE_PASSWORD:?Missing scoped Collector password}"
: "${OTEL_PUBLIC_CLICKHOUSE_PASSWORD:?Missing public Collector password}"
: "${STUDIO_CLICKHOUSE_PASSWORD:?Missing Studio application password}"
: "${VECTOR_SCOPED_CLICKHOUSE_PASSWORD:?Missing Vector span writer password}"
: "${VECTOR_PLATFORM_CLICKHOUSE_PASSWORD:?Missing Vector diagnostics writer password}"
passwords=("$OTEL_SCOPED_CLICKHOUSE_PASSWORD" "$OTEL_PUBLIC_CLICKHOUSE_PASSWORD" "$STUDIO_CLICKHOUSE_PASSWORD"
    "$VECTOR_SCOPED_CLICKHOUSE_PASSWORD" "$VECTOR_PLATFORM_CLICKHOUSE_PASSWORD")
if [[ -n ${HYPERDX_CLICKHOUSE_PASSWORD:-} ]]; then passwords+=("$HYPERDX_CLICKHOUSE_PASSWORD"); fi
for i in "${!passwords[@]}"; do
    for ((j=0; j<i; j++)); do
        if [[ ${passwords[i]} == "${passwords[j]}" ]]; then
            echo 'Use distinct service credentials.' >&2
            exit 1
        fi
    done
done

create_account() {
    local digest
    digest=$(printf '%s' "$2" | sha256sum | cut -d' ' -f1)
    printf "CREATE USER IF NOT EXISTS %s IDENTIFIED WITH sha256_hash BY '%s';\n" "$1" "$digest"
}

{
    create_account vector_platform "$VECTOR_PLATFORM_CLICKHOUSE_PASSWORD"
    create_account vector_scoped "$VECTOR_SCOPED_CLICKHOUSE_PASSWORD"
    create_account otel_scoped "$OTEL_SCOPED_CLICKHOUSE_PASSWORD"
    create_account otel_public "$OTEL_PUBLIC_CLICKHOUSE_PASSWORD"
    create_account studio_telemetry "$STUDIO_CLICKHOUSE_PASSWORD"
    cat "$here/collector-writer.sql" "$here/collector-roles.sql"
    echo 'GRANT INSERT ON platform_telemetry.spans TO vector_platform;'
    echo 'GRANT INSERT ON marie_scoped_ingest.spans TO vector_scoped;'
    echo 'GRANT marie_collector_public TO otel_public;'
    echo 'GRANT marie_studio_app TO studio_telemetry;'
    if [[ -n ${HYPERDX_CLICKHOUSE_PASSWORD:-} ]]; then
        create_account hyperdx_telemetry "$HYPERDX_CLICKHOUSE_PASSWORD"
        echo 'GRANT marie_hyperdx_reader TO hyperdx_telemetry;'
    fi
} | clickhouse-client "$@" --multiquery
