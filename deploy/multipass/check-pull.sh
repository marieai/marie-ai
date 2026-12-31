#!/usr/bin/env bash
# Runs inside the guest. Accept the temporary CA and pull credential only on stdin.
set -euo pipefail
set +x
umask 077
[[ $# == 4 && $1 == "$(cat /etc/m3forge-pilot-id)" ]]
[[ $2 == "$(k3s kubectl get namespace kube-system -o 'jsonpath={.metadata.uid}')" ]]
[[ $3 =~ ^10\.[0-9]+\.[0-9]+\.[0-9]+:18301$ && $4 =~ ^probe-[a-f0-9]{12}$ ]]
base=/var/lib/rancher/k3s/agent/etc/containerd/certs.d
dir=$base/$3
read -r ca
read -r auth
# containerd discovers CAs at this registry-specific path without restarting K3s.
mkdir -p "$base"
mkdir "$dir"
cleanup_pull() {
  local result=$?
  trap '' INT TERM HUP
  rm -f -- "$dir/ca.crt"
  rmdir "$dir"
  exit "$result"
}
trap cleanup_pull EXIT
trap 'exit 130' INT TERM HUP
printf '%s' "$ca" | base64 -d > "$dir/ca.crt"
mapfile -t pins
[[ ${#pins[@]} == 1 || ${#pins[@]} == 13 ]]
for ref in "${pins[@]}"; do
  [[ $ref == "$3/deploy-bot/"* && ${ref#"$3/deploy-bot/"} =~ ^[a-z0-9-]+@sha256:[0-9a-f]{64}$ ]]
  if k3s crictl pull "$ref" &>/dev/null; then echo 'Unexpected anonymous pull' >&2; exit 1; fi
  CRICTL_AUTH="$auth" k3s crictl pull "$ref" >/dev/null
  k3s crictl inspecti "$ref" | grep -F "$ref" >/dev/null
  echo "K3s pulled ${ref##*/}"
done
