#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
check_state
multipass start "$vm"
check_vm
if [[ -e $state/cluster-uid ]]; then
  deadline=$((SECONDS + 120))
  until k get --raw=/readyz >/dev/null 2>&1; do
    ((SECONDS < deadline)) || die 'K3s API did not become ready after start'
    sleep 2
  done
  check_cluster
fi
