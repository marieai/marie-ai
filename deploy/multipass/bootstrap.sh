#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
check_vm
if [[ -e $state/cluster-uid ]]; then
  check_cluster
else
  if ! guest sudo test -s /etc/m3forge-cluster-uid; then
    # Resume a verified guest whose first boot did not run the installer.
    guest sudo bash -s -- "$owner" < "$here/install-k3s.sh"
  fi
  recorded=$(guest sudo cat /etc/m3forge-cluster-uid)
  [[ -n $recorded && $recorded == "$(cluster_uid)" ]] || die 'First-boot cluster identity mismatch'
  uid=$recorded
  [[ $uid =~ ^[a-f0-9-]{36}$ ]] || die 'Invalid cluster UID'
  (set -C; printf '%s\n' "$uid" > "$state/cluster-uid")
fi
"$here/verify.sh"
