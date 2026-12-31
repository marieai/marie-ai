#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
if [[ -e $state/cluster-uid ]]; then check_cluster; else check_vm; fi
multipass stop "$vm"
