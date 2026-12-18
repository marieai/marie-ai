#!/usr/bin/env bash
# Run with writers stopped. Supply the psql command, including any docker exec prefix.
set -euo pipefail

finish=COMMIT
if [[ ${1:-} == --dry-run ]]; then
    finish=ROLLBACK
    shift
fi
if (( $# == 0 )); then
    echo "Usage: $0 [--dry-run] docker exec -i marie-psql-server psql -U postgres -d postgres" >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
schema="$root/config/psql/schema"
publisher="${MARIE_STUDIO_ROOT:-$root/../marie-studio}/packages/@marie/db/prisma/invariants/publish-execution.sql"
prepare="$root/tools/runtime/prepare-execution-catalog.sql"
for file in "$prepare" "$schema/139_shared_catalog.sql" "$publisher" "$schema/140_agent_catalog.sql" \
    "$schema/143_agent_mcp_tools.sql" "$schema/144_mcp_workspace_scope.sql"; do
    [[ -s "$file" ]] || { echo "Missing SQL file $file" >&2; exit 1; }
done

{
    cat <<'SQL'
BEGIN;
SET LOCAL lock_timeout = '5s';
SELECT pg_advisory_xact_lock(hashtext('marie_runtime.execution_catalog_upgrade'));
SQL
    cat "$prepare"
    cat "$schema/139_shared_catalog.sql"
    printf '\n'
    sed 's/{schema}/marie_scheduler/g' "$schema/143_agent_mcp_tools.sql"
    cat "$schema/144_mcp_workspace_scope.sql"
    cat "$publisher"
    printf '\n'
    cat "$schema/140_agent_catalog.sql"
    printf '\n%s;\n' "$finish"
} | "$@" -X -v ON_ERROR_STOP=1 -f -
