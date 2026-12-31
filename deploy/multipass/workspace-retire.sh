#!/usr/bin/env bash
# Retire the child while its Helm identity, provider and storage still exist.
# Sourced only by the opt-in workspace rehearsal.
: "${work:?}" "${ns:?}" "${id:?}" "${workload:?}" "${history:?}" "${module:?}"
: "${receipts:?}" "${resources:?}" "${child_objects:?}" "${prepared:?}"
# shellcheck source=/dev/null
source "$module/scripts/flux-dev/remove-resources.sh"

remove_receipted() {
  local path=$1 resource=$2 namespace=$3 expected
  expected=$(awk -v p="$path" '$1==p {uid=$2} END {print uid}' "$receipts")
  [[ $expected =~ ^[a-f0-9-]{36}$ ]]
  delete_owned "$path" "$expected"
  guest sudo k3s kubectl -n "$namespace" wait --for=delete "$resource" --timeout=120s >/dev/null
  awk -v p="$path" '$1!=p' "$receipts" > "$work/left"
  mv "$work/left" "$receipts"
}

retire_workspace() {
  check_slot
  local path name resource_uid live
  path="/apis/batch/v1/namespaces/$workload/jobs/$id-enroll"
  if grep -q "^$path " "$receipts"; then
    remove_receipted "$path" "job/$id-enroll" "$workload"
  fi
  path="/apis/kustomize.toolkit.fluxcd.io/v1/namespaces/$ns/kustomizations/$id"
  if grep -q "^$path " "$receipts"; then
    # A retry after the plan is gone still has to check the release and PVCs.
    printf '%s\n' "$id" > "$work/retiring"
    remove_receipted "$path" "kustomization/$id" "$ns"
  elif [[ -s $work/retiring ]]; then
    [[ $(<"$work/retiring") == "$id" ]] || return 1
    live=$(k -n "$ns" get kustomization "$id" --ignore-not-found -o name) || return 1
    [[ -z $live ]] || return 1
  else
    return 0
  fi
  check_slot
  live=$(k -n "$ns" get helmrelease platform --ignore-not-found -o json)
  if [[ -n $live ]]; then
    resource_uid=$(jq -er --arg id "$id" --arg ctl "$ns" --arg child "$workload" --arg hist "$history" '
      select(.metadata.labels["kustomize.toolkit.fluxcd.io/name"]==$id and
        .metadata.labels["kustomize.toolkit.fluxcd.io/namespace"]==$ctl and
        .spec.chartRef.name==$id and .spec.targetNamespace==$child and
        .spec.releaseName==$child and .spec.storageNamespace==$hist and .spec.suspend!=true) | .metadata.uid' <<< "$live")
    [[ ! -s $work/release-uid || $resource_uid == "$(<"$work/release-uid")" ]]
    delete_owned "/apis/helm.toolkit.fluxcd.io/v2/namespaces/$ns/helmreleases/platform" "$resource_uid"
    guest sudo k3s kubectl -n "$ns" wait --for=delete helmrelease/platform --timeout=6m >/dev/null
  fi
  k -n "$workload" get jobs -o json | jq -r --arg ctl "$ns" --arg child "$workload" '
    .items[] | select(.metadata.labels["helm.toolkit.fluxcd.io/name"]=="platform" and
      .metadata.labels["helm.toolkit.fluxcd.io/namespace"]==$ctl and
      .metadata.labels["app.kubernetes.io/instance"]==$child and .metadata.annotations["helm.sh/hook"]) |
    [.metadata.name,.metadata.uid]|@tsv' > "$work/hooks"
  while read -r -u 7 name resource_uid; do
    delete_owned "/apis/batch/v1/namespaces/$workload/jobs/$name" "$resource_uid"
  done 7< "$work/hooks"
  guest sudo k3s kubectl -n "$workload" wait --for=delete pod --all --timeout=3m >/dev/null
  live=$(k -n "$history" get secrets -o name)
  [[ -z $live ]]
  live=$(k -n "$workload" get services,deployments,statefulsets,jobs -o name)
  [[ -z $live ]]
  k -n "$workload" get externalsecrets -o json | jq -r --arg id "$id" --arg ctl "$ns" '
    .items[] | select(.spec.secretStoreRef.name==$id and
      .metadata.labels["kustomize.toolkit.fluxcd.io/name"]==$id and
      .metadata.labels["kustomize.toolkit.fluxcd.io/namespace"]==$ctl) |
      [.metadata.name,.metadata.uid]|@tsv' > "$work/projections-to-remove"
  while read -r -u 7 name resource_uid; do
    delete_owned "/apis/external-secrets.io/v1/namespaces/$workload/externalsecrets/$name" "$resource_uid"
  done 7< "$work/projections-to-remove"
  check_slot
  k -n "$workload" get pvc -o json | jq -r --arg id "$id" --slurpfile approved "$work/claims" '
    .items[] | .metadata.name as $name |
    select(.spec.storageClassName==$id and .spec.volumeName==($id+"-"+$name) and
      any($approved[0][]; .name==$name)) | [$name,.metadata.uid]|@tsv' > "$work/claims-to-remove"
  while read -r -u 7 name resource_uid; do
    if [[ -s $work/bound ]]; then
      jq -e --arg n "$name" --arg u "$resource_uid" 'all(.[]; .name!=$n or .uid==$u)' "$work/bound" >/dev/null
    fi
    k get pv "$id-$name" -o json | jq -e --arg uid "$resource_uid" '.spec.claimRef.uid==$uid' >/dev/null
    delete_owned "/api/v1/namespaces/$workload/persistentvolumeclaims/$name" "$resource_uid"
  done 7< "$work/claims-to-remove"
  guest sudo k3s kubectl -n "$workload" wait --for=delete pvc --all --timeout=90s >/dev/null
  echo 'Retired Flux release, projections and retained claims'
}

probe_removed() {
  local live
  for _ in {1..45}; do
    live=$(k -n "$ns" get "$resources",helmreleases -o name) || return 1
    [[ -z $live ]] || { sleep 1; continue; }
    live=$(k -n "$workload" get "$child_objects" -o name) || return 1
    [[ -z $live ]] || { sleep 1; continue; }
    live=$(k get pv,storageclass,validatingadmissionpolicy,validatingadmissionpolicybinding -o name) || return 1
    [[ $live != *"/$id"* ]] || { sleep 1; continue; }
    check_slot || return 1
    if [[ $prepared == yes ]]; then storage remove || return 1; fi
    return 0
  done
  return 1
}
