#!/usr/bin/env bash
# shellcheck disable=SC2031 # The setup subshell leaves the control namespace unchanged.
# Operator-only disposable installation on the registered single VM.
: "${workload:?}" "${workload_uid:?}" "${history:?}" "${ns:?}" "${module:?}"
: "${here:?}" "${id:?}" "${work:?}" "${vm:?}" "${bridge:?}" "${writer:?}" "${repo:?}" "${container:?}"
check_slot
child_objects=pods,pvc,resourcequotas,services,deployments,statefulsets,jobs,externalsecrets,secretstores,secrets,networkpolicies
for scope in "$workload:$child_objects" "$history:secrets" "$ns:helmreleases"; do
  existing=$(k -n "${scope%:*}" get "${scope#*:}" -o name)
  [[ -z $existing ]] || die 'The rehearsal needs an empty slot'
done
prepared=no
source "$here/workspace-retire.sh"
source "$here/workspace-phase.sh"
# Release the admission fixtures before Helm creates its accounts.
for sa in "$workload" "$workload-m3forge"; do
  remove_receipted "/api/v1/namespaces/$workload/serviceaccounts/$sa" "serviceaccount/$sa" "$workload"
done
volume_ns=$workload
jq -e .active "$work/candidate.json" > "$work/inventory.json"
source "$here/prepare-volumes.sh"
storage arm
create_object /apis/networking.k8s.io/v1 networkpolicies "$id" "$workload" <<YAML
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: $id}
spec:
  podSelector: {}
  policyTypes: [Ingress]
  ingress:
    - from:
        - podSelector: {}
YAML
source "$here/probe-rbac.sh"
for sa in apply-plan apply-workloads "$id"; do make_account "$sa"; done
verbs=get,list,watch,create,update,patch,delete
grant "$ns" "$id-plan" apply-plan "$verbs" helmreleases.helm.toolkit.fluxcd.io
grant "$workload" "$id-project" apply-plan "$verbs" externalsecrets.external-secrets.io
grant "$history" "$id-helm" apply-workloads "$verbs" secrets
grant "$workload" "$id-release" apply-workloads "$verbs" services,serviceaccounts,configmaps,persistentvolumeclaims,deployments.apps,statefulsets.apps,jobs.batch,poddisruptionbudgets.policy
grant "$workload" "$id-observe" apply-workloads get,list,watch pods,replicasets.apps,events,endpoints
grant "$workload" "$id-read" "$id" get,list,watch pods,deployments.apps
grant "$workload" "$id-forward" "$id" get,create pods/portforward

git_writer=$writer
export M3CTL=$work/m3ctl GOWORK=off
source "$here/probe-bao.sh"
printf 'guest=%s\nprovider=%s\nsupervisor_pid=%s\ngitea_container=%s\n' "$vm" "$url" "$pid" "$container" > "$work/providers"
bind_bao
jq -n --arg vm "$vm" --arg ns "$workload" --arg uid "$workload_uid" --arg id "$id" '
  {target:$vm,organization:$id,namespace:$ns,namespaceUID:$uid,release:$ns,environment:$id,
   store:$id,operation:$id,generation:1}' > "$work/binding.json"
dir=$work/desired/environments/$workload
SSL_CERT_FILE="$work/ca.crt" BAO_ADDR="$url" BAO_TOKEN="$writer" \
  "$M3CTL" environment credentials --binding "$work/binding.json" --journal "$work/journal.json" \
  --initialize > "$dir/projections.yaml"
request "$root" -f "$url/v1/sys/storage/raft/snapshot" -o "$work/initial.snapshot"
[[ -s $work/initial.snapshot ]]
cat > "$dir/kustomization.yaml" <<YAML
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources: [projections.yaml]
YAML
# Only the operator can update setup credentials. ESO can read the provider key.
jq -n --arg setup "secret/data/m3forge-setup/$vm/$id/$workload_uid/*" --arg provider "secret/data/$prefix/hyperdx-provider" '
  {capabilities:["read","create","update"]} as $permissions |
  {policy:({path:{($setup):$permissions,($provider):$permissions}}|tojson)}' |
  post sys/policies/acl/setup >/dev/null

setup_child() (
  check_slot
  local phase=$1 cluster_ca ip token
  export ctx=$vm DEV=$work
  cluster_ca=$(k config view --minify --raw -o 'jsonpath={.clusters[0].cluster.certificate-authority-data}')
  ip=$(k get node "$vm" -o 'jsonpath={.status.addresses[?(@.type=="InternalIP")].address}')
  k -n "$ns" create token "$id" --duration=10m |
    jq -Rse --arg vm "$vm" --arg ca "$cluster_ca" --arg server "https://$ip:6443" '
    rtrimstr("\n")|select(length>0) as $token |
    {apiVersion:"v1",kind:"Config","current-context":$vm,
     clusters:[{name:$vm,cluster:{server:$server,"certificate-authority-data":$ca}}],
     contexts:[{name:$vm,context:{cluster:$vm,user:"setup"}}],
     users:[{name:"setup",user:{token:$token}}]}' > "$DEV/config"
  token=$(echo '{"policies":["setup"],"no_default_policy":true,"ttl":"10m"}' |
    post auth/token/create | jq -er .auth.client_token)
  # shellcheck disable=SC2030 # The setup subshell forwards into the workload namespace.
  local ns=$workload
  # shellcheck source=/dev/null
  source "$module/scripts/flux-dev/forward.sh"
  if [[ $phase == issuers ]]; then
    forward gitea 3000 GITEA_PORT
    forward hyperdx 8000 HYPERDX_PORT
  else
    forward m3forge-application 3000 STUDIO_PORT
  fi
  KUBECONFIG=$DEV/config SSL_CERT_FILE=$DEV/ca.crt BAO_ADDR=$url BAO_TOKEN=$token \
    "$M3CTL" environment setup-dev --phase "$phase" --multipass
)

create_object /apis/kustomize.toolkit.fluxcd.io/v1 kustomizations "$id" <<YAML
apiVersion: kustomize.toolkit.fluxcd.io/v1
kind: Kustomization
metadata: {name: $id}
spec:
  interval: 15s
  retryInterval: 10s
  timeout: 11m
  path: ./environments/$workload
  sourceRef: {kind: GitRepository, name: $id}
  serviceAccountName: apply-plan
  wait: true
  prune: false
  deletionPolicy: Orphan
YAML
publish_slot projections
guest sudo k3s kubectl -n "$workload" wait --for=condition=Ready externalsecrets --all --timeout=90s >/dev/null
k -n "$workload" get externalsecrets -o json | jq -e --arg id "$id" '
  (.items|length)==9 and all(.items[]; .spec.secretStoreRef.name==$id)' >/dev/null
# Exercise the real release contract with the Flux writer's permissions.
for phase in infrastructure migrating active suspended; do
  approved=$(jq -er --arg p "$phase" '.phaseValuesSHA256[$p]' "$work/candidate.json")
  ctl=$ns
  ctl=$ctl ns=$workload hist=$history chart=$id DEV=$work pack=$work dir=$work app_name="" render_release
  k -n "$ns" --as="system:serviceaccount:$ns:apply-plan" create --dry-run=server --validate=strict \
    -f - -o json < "$work/release.yaml" > "$work/preview"
  [[ $(jq -c .spec.values "$work/preview" | tr -d '\n' | sha256sum | cut -d' ' -f1) == "$approved" ]]
  echo "Verified $phase HelmRelease with the scoped Flux identity"
done
# shellcheck source=/dev/null
source "$module/scripts/flux-dev/enrollment-job.sh"
gateway_image=$(jq -er '.images["marie-gateway"]' "$work/candidate.json")
render_enrollment_job "$workload" "$gateway_image" | yq -o=json . |
  jq --arg name "$id-enroll" 'del(.metadata.generateName,.spec.ttlSecondsAfterFinished) |
    .metadata.name=$name' > "$work/enroll.json"
k -n "$workload" create --dry-run=server -f - < "$work/enroll.json" >/dev/null
if [[ $1 == --blank-preflight ]]; then
  existing=$(k -n "$ns" get helmreleases -o name)
  [[ -z $existing ]]
  echo 'Integrated preflight passed without installing a HelmRelease'
  return 0
fi
[[ $1 == --blank-workspace ]] || die 'Installation requires --blank-workspace'
sed -i 's/\[projections.yaml\]/[projections.yaml, release.yaml]/' "$dir/kustomization.yaml"
advance_slot infrastructure
setup_child issuers > "$dir/provider.yaml"
sed -i 's/\[projections.yaml, release.yaml\]/[projections.yaml, provider.yaml, release.yaml]/' "$dir/kustomization.yaml"
publish_slot provider
guest sudo k3s kubectl -n "$workload" wait --for=condition=Ready "externalsecret/$workload-hyperdx-provider" --timeout=90s >/dev/null
advance_slot migrating
check_slot
create_object /apis/batch/v1 jobs "$id-enroll" "$workload" < "$work/enroll.json"
guest sudo k3s kubectl -n "$workload" wait --for=condition=Complete "job/$id-enroll" --timeout=110s
remove_receipted "/apis/batch/v1/namespaces/$workload/jobs/$id-enroll" "job/$id-enroll" "$workload"
advance_slot active
setup_child studio > "$work/first-login"
echo "Verified authenticated Studio setup and Main"
executor=$(k -n "$workload" get services -o json | jq -er '.items[].metadata.name|select(startswith("ex-"))')
guest sudo k3s kubectl -n "$workload" exec -i "deployment/$workload-server" -- python - --address "$executor:52010" \
  < "$here/../../tools/sandbox/mock_executor_smoke.py"
# shellcheck source=/dev/null
DEV=$work source "$module/scripts/flux-dev/database-marker.sh"
ns=$workload DEV=$work save_marker
echo "Usage after workspace setup and mock execution"
storage report
advance_slot suspended
k -n "$workload" get deploy,sts -o json | jq -e '(.items|length)==12 and all(.items[];.spec.replicas==0)' >/dev/null
guest sudo k3s kubectl -n "$workload" wait --for=delete pod --all --timeout=180s >/dev/null
advance_slot active
ns=$workload DEV=$work verify_marker
setup_child studio > "$work/resumed-login"
cmp "$work/first-login" "$work/resumed-login"
echo 'Verified Blank Workspace login, mock execution, suspension and resume'
