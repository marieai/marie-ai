#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
[[ $# == 1 && $1 == "$vm" ]] || die "Pass the exact VM name to confirm deletion: $vm"
if [[ -e $state/cluster-uid ]]; then check_cluster; else check_vm; fi
# Leave the machine recoverable. Never purge other Multipass instances.
multipass delete "$vm"
echo "Recover with multipass recover $vm. Local records retained at $state."
