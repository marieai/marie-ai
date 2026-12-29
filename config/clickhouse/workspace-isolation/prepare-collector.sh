#!/usr/bin/env bash
# Run with the ClickHouse operator's client configuration. Only hashes go to SQL.
set -euo pipefail
set +x
here=$(cd -- "$(dirname -- "$0")" && pwd)
: "${OTEL_SCOPED_CLICKHOUSE_PASSWORD:?Missing scoped Collector password}"
: "${OTEL_PUBLIC_CLICKHOUSE_PASSWORD:?Missing public Collector password}"
: "${STUDIO_CLICKHOUSE_PASSWORD:?Missing Studio application password}"
if [[ $OTEL_SCOPED_CLICKHOUSE_PASSWORD == "$OTEL_PUBLIC_CLICKHOUSE_PASSWORD" ||
      $STUDIO_CLICKHOUSE_PASSWORD == "$OTEL_SCOPED_CLICKHOUSE_PASSWORD" ||
      $STUDIO_CLICKHOUSE_PASSWORD == "$OTEL_PUBLIC_CLICKHOUSE_PASSWORD" ]]; then
    echo 'Use distinct service credentials.' >&2
    exit 1
fi

if [[ -n ${HYPERDX_CLICKHOUSE_PASSWORD:-} ]] &&
    [[ $HYPERDX_CLICKHOUSE_PASSWORD == "$OTEL_SCOPED_CLICKHOUSE_PASSWORD" ||
       $HYPERDX_CLICKHOUSE_PASSWORD == "$OTEL_PUBLIC_CLICKHOUSE_PASSWORD" ||
       $HYPERDX_CLICKHOUSE_PASSWORD == "$STUDIO_CLICKHOUSE_PASSWORD" ]]; then
    echo 'Use a distinct HyperDX credential.' >&2
    exit 1
fi

create_account() {
    local digest
    digest=$(printf '%s' "$2" | sha256sum | cut -d' ' -f1)
    printf "CREATE USER IF NOT EXISTS %s IDENTIFIED WITH sha256_hash BY '%s';\n" "$1" "$digest"
}

{
    create_account otel_scoped "$OTEL_SCOPED_CLICKHOUSE_PASSWORD"
    create_account otel_public "$OTEL_PUBLIC_CLICKHOUSE_PASSWORD"
    create_account studio_telemetry "$STUDIO_CLICKHOUSE_PASSWORD"
    cat "$here/collector-writer.sql" "$here/collector-roles.sql"
    echo 'GRANT marie_collector_public TO otel_public;'
    echo 'GRANT marie_studio_app TO studio_telemetry;'
    if [[ -n ${HYPERDX_CLICKHOUSE_PASSWORD:-} ]]; then
        create_account hyperdx_telemetry "$HYPERDX_CLICKHOUSE_PASSWORD"
        echo 'GRANT marie_hyperdx_reader TO hyperdx_telemetry;'
    fi
} | clickhouse-client "$@" --multiquery
