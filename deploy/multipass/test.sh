#!/usr/bin/env bash
# Exercise lifecycle guards with a fake Multipass CLI, never a real VM.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PATH="$work:$PATH" XDG_STATE_HOME="$work/state" VM_NAME=m3forge-k8s-01
export MOCK="$work"
cat > "$work/multipass" <<'MOCK'
#!/usr/bin/env bash
set -eu
echo "$*" >> "$MOCK/log"
case "$1" in
  list) printf '{"list":[]}\n' ;;
  launch)
    cat > "$MOCK/config"
    sed -n 's/^    content: "\(.*\)"/\1/p' "$MOCK/config" > "$MOCK/owner"
    ;;
  info) printf '{"info":{"m3forge-k8s-01":{"state":"Running","ipv4":["10.1.2.3"]}}}\n' ;;
  exec)
    case "$*" in
      *'cat /etc/m3forge-pilot-id') cat "$MOCK/owner" ;;
      *'cloud-init status --wait') ;;
      *'test -s /etc/m3forge-cluster-uid') ;;
      *'cat /etc/m3forge-cluster-uid') cat "$MOCK/uid" ;;
      *'get namespace ctl-'*) echo "${MOCK_CTL_UID:-control-uid}" ;;
      *"get secrets,gitrepositories,ocirepositories,kustomizations"*) echo gitrepository/live ;;
      *"get namespace m3-"*) echo "${MOCK_NS_UID:-switched}" ;;
      *"get pods,secrets,secretstores,externalsecrets"*) echo pod/live ;;
      *"get pods,pvc,"*) echo persistentvolumeclaim/occupied ;;
      *'wait --for=create node/'*) touch "$MOCK/registered" ;;
      *'wait --for=condition=Ready node/'*) test -f "$MOCK/registered" ;;
      *'wait --for=create storageclass/local-path'*) touch "$MOCK/storage" ;;
      *'get storageclass local-path') test -f "$MOCK/storage" ;;
      *'get --raw=/readyz'|*'df -h /var/lib/rancher'|*'df -i /var/lib/rancher') ;;
      *'create namespace '*) echo 'AlreadyExists' >&2; exit 1 ;;
      *'get node m3forge-k8s-01'*) echo 10.1.2.3 ;;
      *'config view --minify --raw'*) echo synthetic-ca ;;
      *'create token pilot-inspector --duration=10m') echo synthetic-token ;;
      *'get namespace kube-system'*) cat "$MOCK/uid" ;;
      *) exit 23 ;;
    esac ;;
  stop|start|delete) ;;
  *) exit 24 ;;
esac
MOCK
chmod +x "$work/multipass"
reject() {
  if "$@" > "$work/out" 2>&1; then echo "Unexpected success $*" >&2; exit 1; fi
}
reject ./probe-delivery.sh --blank-preflight
grep -q "No local ownership record" "$work/out"
reject ./probe-delivery.sh --blank-workspace
grep -q "No local ownership record" "$work/out"
reject ./probe-delivery.sh --blank-release
grep -q "No local ownership record" "$work/out"
reject ./probe-credentials.sh --restore-snapshot unexpected
grep -q "usage:" "$work/out"
reject ./probe-credentials.sh --restore-snapshot
grep -q "No local ownership record" "$work/out"
reject ./probe-delivery.sh --unknown
grep -q "usage:" "$work/out"
reject env VM_NAME=primary ./create.sh
reject ./stop.sh
test ! -s "$work/log"
uuidgen > "$work/uid"
./create.sh
cmp "$work/uid" "$XDG_STATE_HOME/m3forge/multipass/$VM_NAME/cluster-uid"
grep -q "^runcmd:" "$work/config"
grep -q "/usr/local/sbin/m3forge-install-k3s" "$work/config"
sed -n "s/^    content: '\(.*\)'/\1/p" "$work/config" | base64 -d | cmp - install-k3s.sh
grep -q 'launch 24.04 .*--cpus 12 --memory 24G --disk 100G' "$work/log"
grep -Eq '^[a-f0-9-]{36}$' "$work/owner"
reject ./create.sh
test "$(grep -c '^launch ' "$work/log")" = 1
./stop.sh
grep -qx 'stop m3forge-k8s-01' "$work/log"
reject ./destroy.sh
echo original > "$XDG_STATE_HOME/m3forge/multipass/$VM_NAME/cluster-uid"
echo replaced > "$work/uid"
reject ./start.sh
grep -q "Cluster identity mismatch" "$work/out"
reject ./stop.sh
grep -q "Cluster identity mismatch" "$work/out"
reject ./bootstrap.sh
grep -q 'Cluster identity mismatch' "$work/out"
for step in controllers inspect probe-credentials probe-delivery probe-storage; do
  reject "./$step.sh"
  grep -q "Cluster identity mismatch" "$work/out"
done
reject ./verify.sh
grep -q 'Cluster identity mismatch' "$work/out"
reject ./destroy.sh "$VM_NAME"
echo original > "$work/uid"
./bootstrap.sh > "$work/boot"
test -e "$work/storage"
reject ./controllers.sh
grep -q 'reservation failed' "$work/out"
slot=$(cut -c1-6 "$work/owner")
state="$XDG_STATE_HOME/m3forge/multipass/$VM_NAME"
uuidgen > "$state/ctl-$slot.uid"
reject ./probe-managed.sh
grep -q "Control namespace mismatch" "$work/out"
reject ./probe-delivery.sh
grep -q "Control namespace mismatch" "$work/out"
reject env MOCK_CTL_UID="$(<"$state/ctl-$slot.uid")" ./probe-delivery.sh
grep -q "requires an empty control namespace" "$work/out"
echo control-uid > "$state/ctl-$slot.uid"
echo fixture > "$state/m3-$slot.uid"
uuidgen > "$state/ctl-$slot.uid"
reject env MOCK_CTL_UID="$(<"$state/ctl-$slot.uid")" ./probe-managed.sh
grep -q "namespace mismatch" "$work/out"
reject ./probe-storage.sh
grep -q "Workload namespace mismatch" "$work/out"
reject ./probe-credentials.sh
grep -q "Workload namespace mismatch" "$work/out"
uuidgen > "$state/m3-$slot.uid"
reject env MOCK_NS_UID="$(<"$state/m3-$slot.uid")" ./probe-storage.sh
grep -q "requires an empty workload namespace" "$work/out"
reject env MOCK_NS_UID="$(<"$state/m3-$slot.uid")" ./probe-credentials.sh
grep -q "requires an empty workload namespace" "$work/out"
reject ./probe-storage.sh --restart
grep -q 'usage:' "$MOCK/out"
reject env MOCK_NS_UID="$(<"$state/m3-$slot.uid")" ./probe-storage.sh --restart-vm
grep -q "requires an empty workload namespace" "$MOCK/out"
echo 'Restart requires an explicit option and a vacant slot'
echo control-uid > "$state/ctl-$slot.uid"
mkdir "$state/probe.interrupted"
reject env MOCK_NS_UID="$(<"$state/m3-$slot.uid")" ./probe-credentials.sh
grep -q "Check the previous probe" "$work/out"
rmdir "$state/probe.interrupted"
if grep -Eq 'create token|delete --raw' "$work/log"; then exit 1; fi
cat > "$work/m3ctl" <<'CLI'
#!/usr/bin/env bash
set -eu
[[ "$1 $2 $3" == 'environment inspect-target --targets' ]]
[[ "$5 $6 $7 $8" == "--context $VM_NAME --node $VM_NAME" ]]
[[ "${9} ${10} ${11} ${12}" == '--storage-class local-path --eso external-secrets/external-secrets' ]]
config=$(jq -er '.[0] | select(.clusterUID=="original") | .kubeconfig' "$4")
[[ $(stat -c %a "$config") == 600 && $(stat -c %a "$4") == 600 ]]
jq -e '.users[0].user.token == "synthetic-token" and .clusters[0].cluster.server == "https://10.1.2.3:6443"' "$config" >/dev/null
echo '{"scope":"inventory-only"}'
CLI
chmod +x "$work/m3ctl"
M3CTL="$work/m3ctl" ./inspect.sh
jq -e '.scope == "inventory-only"' "$state/inspection.json" >/dev/null
test -z "$(find "$state" -name config)"
echo foreign > "$work/owner"
reject ./bootstrap.sh
reject ./stop.sh
reject ./destroy.sh "$VM_NAME"
test "$(grep -c '^stop ' "$work/log")" = 1
if grep -Eq '^(delete|purge)|sudo bash' "$work/log"; then exit 1; fi
echo 'Lifecycle safeguards passed'

# A guest wait command may consume all of stdin. Cleanup must still process
# every receipt, including RBAC after the orphaned Flux references.
(
  source ./probe-common.sh
  work=$(mktemp -d "$MOCK/cleanup.XXXXXXXX")
  id=probe-test
  ns="ctl-test"
  receipts=$work/removals
  printf '/first %s\n/last %s\n' "$(uuidgen)" "$(uuidgen)" > "$receipts"
  stop_provider() { :; }
  check_slot() { :; }
  k() { cat >/dev/null; echo "$3" >> "$MOCK/deletions"; }
  after_removal() { cat >/dev/null; }
  probe_removed() { return 0; }
  cleanup
) </dev/null
[[ $(<"$MOCK/deletions") == $'/last\n/first' ]]
echo 'Cleanup preserved every UID receipt'

# Losing a create acknowledgement must leave a visible recovery record.
if (
  source ./probe-common.sh
  work=$(mktemp -d "$MOCK/pending.XXXXXXXX")
  id=probe-interrupted
  ns="ctl-test"
  receipts=$MOCK/unresolved
  echo '/unknown pending' > "$receipts"
  stop_provider() { :; }
  check_slot() { :; }
  probe_removed() { return 0; }
  cleanup
) </dev/null 2>"$MOCK/pending-error"; then
  echo 'Cleanup silently accepted an unresolved creation' >&2
  exit 1
fi
[[ -s $MOCK/unresolved ]]
echo 'Unresolved create receipt preserved'

# Preserve init containers, hooks, the sidecar and ordinal-zero volume bindings.
jq -n '[
 {kind:"StatefulSet",metadata:{name:"db"},spec:{
   volumeClaimTemplates:[{metadata:{name:"data"}}],
   template:{metadata:{labels:{role:"db"}},spec:{serviceAccountName:"db",
     initContainers:[{name:"init"}],containers:[{name:"main"},{name:"vector"}],
     volumes:[{name:"config",emptyDir:{}}]}}}},
 {kind:"Job",metadata:{name:"hook",annotations:{"helm.sh/hook":"pre-upgrade"}},
   spec:{template:{spec:{containers:[{name:"migrate"}],restartPolicy:"Never"}}}}
]' > "$MOCK/templates"
jq -f admission-pods.jq "$MOCK/templates" | jq -e '
 .kind=="List" and (.items|length)==2 and
 (.items[0]|.kind=="Pod" and .metadata.labels.role=="db" and
 .spec.serviceAccountName=="db" and .spec.initContainers[0].name=="init" and
 .spec.containers[1].name=="vector" and .spec.volumes[0].name=="config" and
 .spec.volumes[1].persistentVolumeClaim.claimName=="data-db-0") and
 .items[1].spec.containers[0].name=="migrate"' >/dev/null
echo 'Admission templates preserved'

# An older enforcement version could accept fields the pilot does not allow.
if (
  module=$MOCK workload=m3-test here=$PWD
  check_slot() { :; }
  die() { echo "$*" >&2; exit 1; }
  k() {
    if [[ $1 == get ]]; then
      echo '{"metadata":{"labels":{"pod-security.kubernetes.io/enforce":"restricted","pod-security.kubernetes.io/enforce-version":"v1.23"}}}'
    else
      echo pod/occupied
    fi
  }
  source ./probe-admission.sh
) 2>"$MOCK/admission-error"; then exit 1; fi
grep -q 'latest Restricted' "$MOCK/admission-error"
echo 'Outdated Pod Security policy rejected'

# A Multipass child reading stdin must not consume the remaining cleanup list.
(
  work=$MOCK/slot
  mkdir -p "$work/scripts/flux-dev"
  module=$work
  ns="ctl-test" workload=m3-test history=hist-test id=probe-test
  receipts=$work/receipts resources=helmreleases child_objects=pvc prepared=yes
  touch "$work/scripts/flux-dev/remove-resources.sh"
  source ./workspace-retire.sh
  echo "/apis/kustomize.toolkit.fluxcd.io/v1/namespaces/$ns/kustomizations/$id uid" > "$receipts"
  jq -n '[range(8)|{name:("claim"+tostring)}]' > "$work/claims"
  check_slot() { :; }
  remove_receipted() { :; }
  guest() { :; }
  delete_owned() { echo "$1" >> "$work/deleted"; }
  k() {
    case "$*" in
      *'get pvc -o json') jq --arg id "$id" '{items:map({metadata:{name:.name,uid:.name},spec:{storageClassName:$id,volumeName:($id+"-"+.name)}})}' "$work/claims" ;;
      'get pv '*) cat >/dev/null; jq -n --arg uid "${3#"$id-"}" '{spec:{claimRef:{uid:$uid}}}' ;;
      *'get jobs '*|*'get externalsecrets '*) echo '{"items":[]}' ;;
    esac
  }
  retire_workspace
  [[ $(wc -l < "$work/deleted") == 8 ]]
  # Simulate interruption after the plan was removed but before reclaiming PVCs.
  : > "$receipts"
  : > "$work/deleted"
  retire_workspace
  [[ $(wc -l < "$work/deleted") == 8 ]]
) </dev/null
echo 'Retirement checks every claim'

# Only the approved set can be bound. Never overwrite the last verified UIDs
# when an additional, unbound or replacement claim appears.
(
  work=$MOCK/claims-check
  mkdir -p "$work/scripts/flux-dev"
  touch "$work/scripts/flux-dev/render-phase.sh"
  module=$work ns="ctl-test" workload=m3-test history=hist-test id=probe-test branch=pilot
  source ./workspace-phase.sh
  echo '{"claims":{"m3-test/db":1024}}' > "$work/budget"
  k() {
    if [[ $1 == get ]]; then
      echo '{"items":[{"metadata":{"name":"probe-test-db","uid":"pv1"},"spec":{"claimRef":{"uid":"claim1","namespace":"m3-test"}},"status":{"phase":"Bound"}}]}'
    else
      cat "$work/list"
    fi
  }
  echo '{"items":[{"metadata":{"name":"db","uid":"claim1"},"spec":{"storageClassName":"probe-test","volumeName":"probe-test-db"},"status":{"phase":"Bound"}}]}' > "$work/list"
  check_claims
  cp "$work/bound" "$work/original"
  jq '.items+=[{metadata:{name:"extra"}}]' "$work/list" > "$work/extra"
  mv "$work/extra" "$work/list"
  if check_claims; then echo 'Accepted unexpected claim' >&2; exit 1; fi
  cmp "$work/original" "$work/bound"
  jq '.items=.items[0:1]' "$work/list" > "$work/single"
  mv "$work/single" "$work/list"
  jq '.[0].pv="old-uid"' "$work/original" > "$work/bound"
  if check_claims; then echo 'Accepted replacement volume' >&2; exit 1; fi
  jq -e '.[0].pv=="old-uid"' "$work/bound" >/dev/null
)
echo 'Extra claims and replaced volumes rejected'
