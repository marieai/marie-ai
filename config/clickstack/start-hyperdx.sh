#!/bin/sh
set -eu

DEFAULT_SOURCES="$(cat /etc/hyperdx/default-sources.json)"
DEFAULT_CONNECTIONS="$(node -p 'JSON.stringify([{name: "Default", host: "http://marie-clickhouse:8123", username: process.env.CLICKHOUSE_USER, password: process.env.CLICKHOUSE_PASSWORD}])')"
export DEFAULT_SOURCES DEFAULT_CONNECTIONS
exec /bin/sh /etc/local/entry.sh
