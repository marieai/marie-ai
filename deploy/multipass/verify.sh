#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
check_cluster
k get --raw=/readyz
echo
guest sudo k3s kubectl wait --for=create "node/$vm" --timeout=180s
guest sudo k3s kubectl wait --for=condition=Ready "node/$vm" --timeout=180s
k get node "$vm" -o 'custom-columns=NODE:.metadata.name,UID:.metadata.uid,K3S:.status.nodeInfo.kubeletVersion,CPU:.status.allocatable.cpu,RAM:.status.allocatable.memory,PODS:.status.allocatable.pods'
guest sudo k3s kubectl wait --for=create storageclass/local-path --timeout=180s
k get storageclass local-path
guest df -h /var/lib/rancher
guest df -i /var/lib/rancher
check_cluster
printf 'Cluster UID recorded from guest console: %s\n' "$(<"$state/cluster-uid")"
