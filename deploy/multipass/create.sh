#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
cpus=${VM_CPUS:-12}
memory=${VM_MEMORY:-24G}
disk=${VM_DISK:-100G}
[[ $cpus =~ ^[1-9][0-9]*$ && $memory =~ ^[1-9][0-9]*G$ && $disk =~ ^[1-9][0-9]*G$ ]] || die 'Expected integer CPU count and whole G sizes'
[[ ! -e $state ]] || die "Local record already exists at $state. Check status.sh before retrying."
multipass list --format json | jq -e --arg name "$vm" '.list | type=="array" and all(.[]; .name != $name)' >/dev/null ||
  die "Unable to confirm that $vm is unused"
mkdir -p "$(dirname "$state")"
mkdir "$state"
uuidgen > "$state/owner"
sed -e "s/PILOT_UUID/$(<"$state/owner")/g" -e "s@INSTALLER_BASE64@$(base64 -w0 "$here/install-k3s.sh")@" "$here/cloud-init.yaml" |
  multipass launch 24.04 --name "$vm" --cpus "$cpus" --memory "$memory" --disk "$disk" --timeout 900 --cloud-init -
guest cloud-init status --wait
"$here/bootstrap.sh"
check_vm
multipass info "$vm" --format json
