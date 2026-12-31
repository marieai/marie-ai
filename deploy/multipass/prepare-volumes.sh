#!/usr/bin/env bash
# Prepare static, quota-backed local PVs. Let the consumer create claims.
: "${volume_ns:?}" "${work:?}" "${id:?}"
: "${here:?}" "${owner:?}" "${state:?}" "${vm:?}"
storage() {
  guest sudo bash -c "$(<"$here/storage-guest.sh")" _ "$1" "$owner" "$(<"$state/cluster-uid")" "$id"
}
jq -e --arg ns "$volume_ns/" 'select(.bytes==6442450944) | .claims | to_entries |
  select(length==8 and all(.[]; .key|startswith($ns))) |
  map({name:(.key|ltrimstr($ns)),bytes:.value}) | sort_by(.name) |
  select(all(.[]; (.name|test("^[a-z0-9-]+$")) and (.bytes==536870912 or .bytes==1073741824)))' < "$work/inventory.json" > "$work/claims"
jq -r '.[] | [.name,.bytes] | @tsv' "$work/claims" > "$work/sizes"
check_slot
create_object /apis/storage.k8s.io/v1 storageclasses "$id" - <<YAML
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata: {name: $id}
provisioner: kubernetes.io/no-provisioner
volumeBindingMode: WaitForFirstConsumer
reclaimPolicy: Retain
YAML
# shellcheck disable=SC2034 # Read by the callers cleanup hook.
prepared=yes
storage prepare < "$work/sizes"
create_object /api/v1 resourcequotas "$id" "$volume_ns" <<YAML
apiVersion: v1
kind: ResourceQuota
metadata: {name: $id}
spec:
  hard: {requests.storage: 6Gi, persistentvolumeclaims: "8"}
YAML
# Retain the production naming contract and deny equal-total size swaps.
expr=$(jq -r 'map("(object.metadata.name == \\u0027"+.name+"\\u0027 && quantity(dyn(object.spec.resources).requests.storage).compareTo(quantity(\\u0027"+(.bytes|tostring)+"\\u0027)) == 0)") | join(" || ")' "$work/claims")
admission=/apis/admissionregistration.k8s.io/v1
create_object "$admission" validatingadmissionpolicies "$id" - <<YAML
apiVersion: admissionregistration.k8s.io/v1
kind: ValidatingAdmissionPolicy
metadata: {name: $id}
spec:
  failurePolicy: Fail
  matchConstraints:
    resourceRules:
    - {apiGroups: [""], apiVersions: ["v1"], operations: ["CREATE", "UPDATE"], resources: ["persistentvolumeclaims"]}
  validations:
  - expression: "object.spec.storageClassName == '$id' && ($expr)"
    message: "Unapproved Blank volume"
YAML
create_object "$admission" validatingadmissionpolicybindings "$id" - <<YAML
apiVersion: admissionregistration.k8s.io/v1
kind: ValidatingAdmissionPolicyBinding
metadata: {name: $id}
spec:
  policyName: $id
  validationActions: [Deny]
  matchResources:
    namespaceSelector:
      matchLabels: {kubernetes.io/metadata.name: $volume_ns}
YAML
claim() {
  cat <<YAML
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: $1}
spec:
  accessModes: [ReadWriteOnce]
  storageClassName: ${3:-$id}
  resources: {requests: {storage: "$2"}}
YAML
}
deny() {
  if claim "$@" | k -n "$volume_ns" create --dry-run=server -f - >"$work/check" 2>&1; then return 1; fi
  grep -q 'Unapproved Blank volume' "$work/check"
}
for _ in {1..15}; do
  if deny extra 1Mi; then break; fi
  sleep 1
done
deny extra 1Mi
small=$(jq -er 'first(.[] | select(.bytes==536870912)).name' "$work/claims")
large=$(jq -er 'first(.[] | select(.bytes==1073741824)).name' "$work/claims")
claim "$small" 512Mi | k -n "$volume_ns" create --dry-run=server -f - >/dev/null
claim "$large" 1Gi | k -n "$volume_ns" create --dry-run=server -f - >/dev/null
deny "$small" 512Mi local-path
deny "$small" 1Gi
deny "$large" 512Mi
echo 'Rejected extra claim, wrong class and both size swaps'
while read -r name bytes; do
  create_object /api/v1 persistentvolumes "$id-$name" - <<YAML
apiVersion: v1
kind: PersistentVolume
metadata: {name: $id-$name}
spec:
  storageClassName: $id
  persistentVolumeReclaimPolicy: Retain
  capacity: {storage: "$bytes"}
  accessModes: [ReadWriteOnce]
  claimRef: {namespace: $volume_ns, name: $name}
  local: {path: /var/lib/rancher/m3-$id/xfs/$name}
  nodeAffinity:
    required:
      nodeSelectorTerms:
      - matchExpressions:
        - {key: kubernetes.io/hostname, operator: In, values: [$vm]}
YAML
done < "$work/sizes"
