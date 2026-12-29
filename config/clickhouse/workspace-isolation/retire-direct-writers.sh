#!/usr/bin/env bash
# Cutover only. Never pass a shared schema owner as the former Studio account.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
old=${RETIRED_STUDIO_USER:-}
case "$old" in
    default|marie|studio_telemetry|otel_public|otel_scoped|*[!a-zA-Z0-9_]*)
        echo 'Expected a dedicated retired Studio service account.' >&2
        exit 1 ;;
esac
if [[ -n $old ]]; then
    operator=$(clickhouse-client "$@" --query 'SELECT currentUser()')
    [[ $old != "$operator" ]] || { echo 'Cannot retire the operator.' >&2; exit 1; }
fi

clickhouse-client "$@" --multiquery < "$here/agent-writer.sql"
if [[ $(clickhouse-client "$@" --query "SELECT count() FROM system.users WHERE name='marie_agent_traces'") == 1 ]]; then
    clickhouse-client "$@" --query 'REVOKE INSERT ON marie_agent_ingest.spans FROM marie_agent_traces'
fi
if [[ -n $old ]]; then
    {
        printf 'ALTER USER `%s` HOST NONE;\n' "$old"
        for table in logs spans metrics_gauge metrics_sum metrics_histogram metrics_exponential_histogram metrics_summary; do
            printf 'REVOKE INSERT ON telemetry.%s FROM `%s`;\n' "$table" "$old"
        done
    } | clickhouse-client "$@" --multiquery
fi
