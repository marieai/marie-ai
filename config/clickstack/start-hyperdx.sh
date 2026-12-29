#!/bin/sh
set -eu
if [ "${CLICKHOUSE_USER:-}" != hyperdx_telemetry ]; then
  echo 'HyperDX requires the hyperdx_telemetry reader.' >&2
  exit 1
fi
: "${CLICKHOUSE_PASSWORD:?Set HYPERDX_CLICKHOUSE_PASSWORD for the read-only telemetry account}"

DEFAULT_SOURCES="$(cat /etc/hyperdx/default-sources.json)"
DEFAULT_CONNECTIONS="$(node -p 'JSON.stringify([{name: "Default", host: "http://marie-clickhouse:8123", username: process.env.CLICKHOUSE_USER, password: process.env.CLICKHOUSE_PASSWORD}])')"
export DEFAULT_SOURCES DEFAULT_CONNECTIONS
exec /bin/sh /etc/local/entry.sh
