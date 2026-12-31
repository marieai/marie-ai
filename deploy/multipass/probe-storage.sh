#!/usr/bin/env bash
# Verify the Minimal profile with native static local PVs on the owned VM.
set -euo pipefail
source "$(dirname "$0")/probe-common.sh"
[[ $# == 0 || ( $# == 1 && $1 == --restart-vm ) ]] || die 'usage: ./probe-storage.sh [--restart-vm]'
armed=no
stop_provider() {
  if [[ $armed == yes ]]; then
    echo "Check $vm boot with systemctl status k3s and journalctl -b -u k3s" >&2
    echo "Preserve /var/lib/rancher/m3-$id and /etc/systemd/system/k3s.service.d/$id.conf until recovery" >&2
  fi
}
begin_probe m3 Workload pods,pvc,deployments,statefulsets,jobs,resourcequotas
restart_with_storage() {
  local boot node
  check_slot
  # Never cycle a shared node or interrupt an existing release.
  k get nodes -o json | jq -e --arg vm "$vm" '
    (.items|length)==1 and .items[0].metadata.name==$vm' >/dev/null
  k get pods,deployments,statefulsets,daemonsets,jobs,cronjobs,helmreleases -A -o json > "$work/controllers" ||
    die 'Cannot verify workload inventory before restart'
  jq -e 'all(.items[]; .metadata.namespace as $ns |
      ["kube-system","flux-system","external-secrets"]|index($ns)!=null)' "$work/controllers" >/dev/null ||
    die 'Other workloads present on VM'
  k get pv -o json | jq -e --arg id "$id" '
    (.items|length)==8 and all(.items[]; .spec.storageClassName==$id)' >/dev/null
  boot=$(guest cat /proc/sys/kernel/random/boot_id)
  node=$(k get node "$vm" -o jsonpath='{.metadata.uid}')
  [[ $boot =~ ^[a-f0-9-]{36}$ && $node =~ ^[a-f0-9-]{36}$ ]]
  armed=yes
  storage arm
  echo "Restarting owned guest $vm with eight retained claims"
  "$here/stop.sh"
  "$here/start.sh"
  check_slot
  [[ $(guest cat /proc/sys/kernel/random/boot_id) != "$boot" ]]
  guest sudo k3s kubectl wait --for=condition=Ready "node/$vm" --timeout=180s >/dev/null
  [[ $(k get node "$vm" -o jsonpath='{.metadata.uid}') == "$node" ]]
  storage verify
  armed=no
}
after_removal() {
  if [[ $1 == */pods/* ]]; then
    guest sudo k3s kubectl -n "$ns" wait --for=delete "pod/${1##*/}" --timeout=90s >/dev/null
  fi
}
probe_removed() {
  local live
  for _ in {1..30}; do
    live=$(k -n "$ns" get "$resources" -o name) || return 1
    if [[ -z $live ]]; then
      live=$(k get pv,storageclass,validatingadmissionpolicy,validatingadmissionpolicybinding -o name) || return 1
      if [[ $live != *"/$id"* ]]; then
        check_slot
        if [[ $prepared == yes ]]; then
          storage remove || { echo "Inspect /var/lib/rancher/m3-$id on $vm" >&2; return 1; }
        fi
        return 0
      fi
    fi
    sleep 1
  done
  return 1
}
prepared=no
module=${STUDIO:-$(realpath "$here/../../../marie-studio")}/packages/m3ctl
export GOWORK=off
# Only the storage inventory is used. These image references never reach a Pod.
helm package "$module/../../deploy/helm/charts/m3forge" "$here/../helm/charts/marie" -d "$work"
(cd "$module" && go run ./cmd/m3-publish-blank --marie "$work"/marie-*.tgz \
  --studio "$work"/m3forge-*.tgz --output "$work/platform.tgz") > "$work/checksums.json"
jq -n --arg ns "$ns" --arg id "$id" --arg archive "$work/platform.tgz" \
  --arg sha "$(jq -er .archiveSHA256 "$work/checksums.json")" '
  {archive:$archive,archiveSHA256:$sha,namespace:$ns,release:$ns,environment:$id,operation:$id,generation:1,
   blueprint:"blank",executor:"mock",compute:"large",storageProfile:"minimal-v1",storageClass:$id,
   domain:"storage.invalid",phase:"active",images:(
   "postgresql rabbitmq gitea valkey etcd minio minio-client clickhouse hyperdx otel-collector vector marie-gateway marie-executor application"
   | split(" ") | map({key:.,value:("storage.invalid/"+.+":probe@sha256:"+$sha)}) | from_entries)}' > "$work/input"
(cd "$module" && go run ./cmd/m3ctl environment render --file "$work/input" --json) > "$work/inventory.json"
volume_ns=$ns
source "$here/prepare-volumes.sh"
while read -r name bytes; do
  claim "$name" "$bytes" | create_object /api/v1 persistentvolumeclaims "$name"
done < "$work/sizes"

for mode in allocate resume; do
  check_slot
  if [[ $mode == resume ]]; then
    # Remove the first Pod by UID before detaching the guest filesystem.
    path=/api/v1/namespaces/$ns/pods/$id-allocate
    pod_uid=$(awk -v p="$path" '$1==p {uid=$2} END {print uid}' "$receipts")
    [[ $pod_uid =~ ^[a-f0-9-]{36}$ ]]
    printf '{"apiVersion":"v1","kind":"DeleteOptions","preconditions":{"uid":"%s"}}' "$pod_uid" |
      k delete --raw "$path" -f - >/dev/null
    awk -v p="$path" '$1!=p' "$receipts" > "$work/remaining"
    mv "$work/remaining" "$receipts"
    after_removal "$path"
    other=$(k -n "$ns" get pods -o name)
    [[ -z $other ]]
    if [[ ${1:-} == --restart-vm ]]; then
      restart_with_storage
    else
      storage remount
      echo 'Remounted the guest filesystem with project quotas'
    fi
  fi
  pod=$id-$mode
  jq -n --arg pod "$pod" --arg id "$id" --arg mode "$mode" --rawfile test "$here/check-claims.py" --slurpfile list "$work/claims" '
    $list[0] as $vols | {apiVersion:"v1",kind:"Pod",metadata:{name:$pod},spec:{
      restartPolicy:"Never",hostUsers:false,automountServiceAccountToken:false,activeDeadlineSeconds:180,terminationGracePeriodSeconds:1,
      securityContext:{runAsNonRoot:true,runAsUser:1000,runAsGroup:1000,seccompProfile:{type:"RuntimeDefault"}},
      containers:[{name:"verify",image:"docker.io/library/python@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14",
        command:(["python","-B","-c",$test,$mode,$id]+($vols|map(.name+"="+(.bytes|tostring)))),
        securityContext:{allowPrivilegeEscalation:false,readOnlyRootFilesystem:true,capabilities:{drop:["ALL"]}},
        volumeMounts:($vols|map({name:.name,mountPath:("/claims/"+.name)}))}],
      volumes:($vols|map({name:.name,persistentVolumeClaim:{claimName:.name}}))}}' |
    create_object /api/v1 pods "$pod"
  for _ in {1..90}; do
    phase=$(k -n "$ns" get pod "$pod" -o jsonpath='{.status.phase}')
    if [[ $phase == Succeeded || $phase == Failed ]]; then break; fi
    sleep 2
  done
  k -n "$ns" logs "$pod"
  [[ $phase == Succeeded ]]
  k -n "$ns" get pvc -o json | jq -eS --arg id "$id" '
    [.items[] | select(.status.phase=="Bound" and .spec.storageClassName==$id and
      .spec.volumeName==($id+"-"+.metadata.name)) | {name:.metadata.name,uid:.metadata.uid,volume:.spec.volumeName}]
    | sort_by(.name) | select(length==8)' > "$work/$mode.pvc"
  k get pv -o json | jq -eS --arg id "$id" --slurpfile claims "$work/$mode.pvc" '
    [.items[] | select(.status.phase=="Bound" and .spec.storageClassName==$id) |
      {volume:.metadata.name,uid:.metadata.uid,claim:.spec.claimRef.uid}] | sort_by(.volume) |
      select(length==8 and map(.claim)==($claims[0]|map(.uid)))' > "$work/$mode.pv"
done
cmp "$work/allocate.pvc" "$work/resume.pvc"
cmp "$work/allocate.pv" "$work/resume.pv"
echo 'Eight enforced Minimal volumes retained the original data and PVC/PV UIDs'
