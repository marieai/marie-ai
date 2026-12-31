#!/usr/bin/env bash
# Rehearse managed publication on an owned VM. No Helm or workload permissions.
set -euo pipefail
set +x
source "$(dirname "$0")/probe-common.sh"

stop_provider() {
  if declare -F stop_git >/dev/null; then stop_git; fi
  if declare -F stop_bao >/dev/null; then stop_bao; fi
}
check_other_namespaces() {
  local name
  for name in "$workload" "$history"; do
    [[ -s $state/$name.uid && $(k get namespace "$name" -o 'jsonpath={.metadata.uid}') == "$(<"$state/$name.uid")" ]] ||
      die "$name namespace mismatch"
  done
}
check_cluster
slot=${owner:0:6}
workload=m3-$slot
history=hist-$slot
begin_probe ctl Control secrets,gitrepositories,ocirepositories,kustomizations,helmreleases
workload_uid=$(<"$state/$workload.uid")
objects=pods,pvc,secrets,secretstores,externalsecrets,deployments,statefulsets,jobs
empty_workload() {
  local existing
  existing=$(k -n "$workload" get "$objects" -o name) || return 1
  [[ -z $existing ]]
}
empty_workload || die 'Probe requires an empty workload namespace'
existing=$(k -n "$history" get secrets -o name)
[[ -z $existing ]] || die 'Probe requires an empty history namespace'

# Flux orphans projections on Kustomization deletion. Remove only our own
# slot's references after the controller can no longer recreate them.
after_removal() {
  [[ $1 == */kustomizations/environment ]] || return 0
  guest sudo k3s kubectl -n "$ns" wait --for=delete kustomization/environment --timeout=150s >/dev/null || return 1
  local path es_uid name
  k -n "$workload" get externalsecrets -l "kustomize.toolkit.fluxcd.io/name=environment,kustomize.toolkit.fluxcd.io/namespace=$ns" -o json |
    jq -r --arg id "$id" '.items[] | select(.spec.secretStoreRef.name==$id) | [.metadata.name,.metadata.uid] | @tsv' > "$work/projected" || return 1
  while read -r name es_uid; do
    [[ $name == "$workload"-* && $es_uid =~ ^[a-f0-9-]{36}$ ]] || return 1
    path="/apis/external-secrets.io/v1/namespaces/$workload/externalsecrets/$name"
    printf '{"apiVersion":"v1","kind":"DeleteOptions","preconditions":{"uid":"%s"}}' "$es_uid" |
      k delete --raw "$path" -f - >/dev/null || return 1
  done < "$work/projected"
}
probe_removed() {
  local remaining scope
  remaining=$(k -n "$history" get secrets -o name) || return 1
  [[ -z $remaining ]] || return 1
  remaining=$(k get clusterrole/"$id" clusterrolebinding/"$id" --ignore-not-found -o name) || return 1
  [[ -z $remaining ]] || return 1
  for scope in "$ns" "$workload"; do
    remaining=$(k -n "$scope" get roles,rolebindings,serviceaccounts -o name) || return 1
    [[ $remaining != *"/$id"* && $remaining != *"/apply-plan"* ]] || return 1
  done
  for _ in {1..20}; do
    remaining=$(k -n "$ns" get "$resources" -o name) || return 1
    if [[ -z $remaining ]] && empty_workload; then return 0; fi
    sleep 1
  done
  return 1
}
module=${STUDIO:-$(realpath "$here/../../../marie-studio")}/packages/m3ctl
export GOWORK=off
(cd "$module" && go build -trimpath -o "$work/m3ctl" ./cmd/m3ctl)
export M3CTL="$work/m3ctl"
source "$here/probe-bao.sh"
bind_bao
printf '%s' "$writer" > "$work/slot-writer"
bao_addr=$url
source "$here/probe-git.sh"
printf '%s' "$writer" > "$work/git-write"
printf '%s' "$parent" > "$work/approved-head"
printf '%s' "$url" > "$work/git-url"

check_slot
source "$here/probe-rbac.sh"
for sa in apply-plan "$id"; do
  make_account "$sa"
done
grant "$workload" "$id-apply" apply-plan get,list,watch,create,update,patch,delete externalsecrets.external-secrets.io
grant "$workload" "$id" "$id" get secretstores.external-secrets.io,externalsecrets.external-secrets.io
grant "$ns" "$id" "$id" get gitrepositories.source.toolkit.fluxcd.io,kustomizations.kustomize.toolkit.fluxcd.io
k create clusterrole "$id" --verb=get --resource=namespaces --resource-name=kube-system \
  --resource-name="$ns" --resource-name="$workload" --resource-name="$history" --dry-run=client -o json |
  create_object "$rbac" clusterroles "$id" -
k create clusterrolebinding "$id" --clusterrole="$id" --serviceaccount="$ns:$id" --dry-run=client -o json |
  create_object "$rbac" clusterrolebindings "$id" -

printf '%s' "$reader" | jq -Rs --arg username "$account" --rawfile ca "$ca" \
  '{apiVersion:"v1",kind:"Secret",metadata:{name:"deployment-git-reader"},stringData:{username:$username,password:., "ca.crt":$ca}}' |
  create_object /api/v1 secrets deployment-git-reader
create_object /apis/source.toolkit.fluxcd.io/v1 gitrepositories desired <<YAML
apiVersion: source.toolkit.fluxcd.io/v1
kind: GitRepository
metadata: {name: desired}
spec:
  interval: 10s
  url: $repo
  ref: {branch: "$branch"}
  secretRef: {name: deployment-git-reader}
YAML
create_object /apis/kustomize.toolkit.fluxcd.io/v1 kustomizations environment <<YAML
apiVersion: kustomize.toolkit.fluxcd.io/v1
kind: Kustomization
metadata: {name: environment}
spec:
  interval: 15s
  retryInterval: 10s
  timeout: 2m
  path: ./environments/$workload
  sourceRef: {kind: GitRepository, name: desired}
  serviceAccountName: apply-plan
  wait: true
  prune: false
  deletionPolicy: Orphan
YAML
guest sudo k3s kubectl -n "$ns" wait --for=condition=Ready gitrepository/desired --timeout=90s
check_slot
cp "$state/cluster-uid" "$work/uid"
cp "$state/$ns.uid" "$work/ctl-uid"
cp "$state/$history.uid" "$work/hist-uid"
k -n "$workload" get secretstore "$id" -ojsonpath='{.metadata.uid}' > "$work/store-uid"
k -n "$ns" get gitrepository desired -ojsonpath='{.metadata.uid}' > "$work/source-uid"
k -n "$ns" get kustomization environment -ojsonpath='{.metadata.uid}' > "$work/kustomization-uid"
jq -n --arg target "$vm" --arg org "$id" --arg workload "$workload" --arg uid "$workload_uid" \
  '{target:$target,organization:$org,namespace:$workload,namespaceUID:$uid,store:$org}' > "$work/binding.json"
cluster_ca=$(k config view --minify --raw -o 'jsonpath={.clusters[0].cluster.certificate-authority-data}')
ip=$(k get node "$vm" -o 'jsonpath={.status.addresses[?(@.type=="InternalIP")].address}')
k -n "$ns" create token "$id" --duration=10m |
  jq -Rse --arg vm "$vm" --arg ca "$cluster_ca" --arg server "https://$ip:6443" '
  rtrimstr("\n") | select(length>0) as $token |
  {apiVersion:"v1",kind:"Config","current-context":$vm,
   clusters:[{name:$vm,cluster:{server:$server,"certificate-authority-data":$ca}}],
   contexts:[{name:$vm,context:{cluster:$vm,user:"observer"}}],
   users:[{name:"observer",user:{token:$token}}]}' > "$work/observer"
observer() { kubectl --kubeconfig "$work/observer" --context "$vm" auth can-i "$@"; }
observer get externalsecrets.external-secrets.io -n "$workload" --quiet
[[ $(observer get secrets -n "$workload" || true) == no ]]
[[ $(observer create pods -n "$workload" || true) == no ]]
# Trust only this probe's CA in the Git subprocess. Leave system trust untouched.
mkdir "$work/bin"
# shellcheck disable=SC2016
printf '#!/bin/sh\nexport GIT_SSL_CAINFO="${0%%/*}/../tls/ca.crt"\nexec "%s" "$@"\n' "$(command -v git)" > "$work/bin/git"
chmod 700 "$work/bin/git"
(cd "$module" && PATH="$work/bin:$PATH" DEV="$work" M3_TEST_MULTIPASS=1 M3_TEST_BAO_ADDR="$bao_addr" \
  go test -tags integration ./internal/hosted -run '^TestManagementFlux$' -count=1 -timeout=5m -v)
jq -e '.projections|length==9' "$work/projection-receipt" >/dev/null
check_slot
echo 'Managed publication verified through all nine ESO projections'
