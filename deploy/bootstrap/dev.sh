#!/usr/bin/env bash
set -euo pipefail

case ${1:-} in
    -h|--help)
        cat <<'USAGE'
Usage: deploy/bootstrap/dev.sh [workspace] [m3ctl instance create options]
       deploy/bootstrap/dev.sh --check [m3ctl system capacity options]

Start Studio and the Marie runtime on local Kubernetes using a chart-bearing
M3 Forge runtime bundle. The default workspace is dev. Use --check to inspect
host capacity first. Set M3CTL to select a specific bundle's bin/m3ctl.
USAGE
        exit 0
        ;;
esac

controller=${M3CTL:-m3ctl}
if [[ -z ${M3CTL:-} ]] && ! command -v m3ctl >/dev/null; then
    controller="${XDG_DATA_HOME:-$HOME/.local/share}/m3-forge/runtime/current/usr/lib/m3-forge/bin/m3ctl"
fi
if ! command -v "$controller" >/dev/null; then
    echo 'Install the M3 Forge runtime bundle or set M3CTL to its bin/m3ctl. See docs/runbooks/developer-bootstrap.md.' >&2
    exit 127
fi

if [[ ${1:-} == --check ]]; then
    shift
    exec "$controller" system capacity "$@"
fi
workspace=dev
if [[ $# -gt 0 && $1 != -* ]]; then
    workspace=$1
    shift
fi
exec "$controller" instance create "$workspace" --blueprint blank "$@"
