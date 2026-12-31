#!/usr/bin/env bash
set -euo pipefail
umask 077
# Used by create.sh and bootstrap.sh.
# shellcheck disable=SC2034
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
vm=${VM_NAME:-m3forge-k8s-01}
die() { echo "$*" >&2; exit 1; }
[[ $vm =~ ^m3forge-k8s-[0-9]{2}$ ]] || die "Expected VM_NAME=m3forge-k8s-NN"
state=${XDG_STATE_HOME:-$HOME/.local/state}/m3forge/multipass/$vm
[[ $state == /* ]] || die 'Use an absolute state directory'
command -v multipass >/dev/null || die 'Install Multipass first with sudo snap install multipass'
guest() { multipass exec --no-map-working-directory "$vm" -- "$@"; }
k() { guest sudo k3s kubectl --request-timeout=20s "$@"; }
check_state() {
  [[ -O $state && ! -L $state && -f $state/owner && ! -L $state/owner ]] || die "No local ownership record for $vm"
  owner=$(<"$state/owner")
  [[ $owner =~ ^[a-f0-9-]{36}$ ]] || die 'Invalid local ownership record'
}
check_vm() {
  check_state
  local actual
  actual=$(guest cat /etc/m3forge-pilot-id)
  [[ $actual == "$owner" ]] || die "Refusing to operate on a replacement VM: $vm"
}
cluster_uid() { k get namespace kube-system -o 'jsonpath={.metadata.uid}'; }
check_cluster() {
  check_vm
  [[ -s $state/cluster-uid ]] || die 'Run bootstrap.sh first'
  local live
  live=$(cluster_uid)
  [[ -n $live && $live == "$(<"$state/cluster-uid")" ]] || die 'Cluster identity mismatch'
}
