#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
check_cluster
slot=${owner:0:6}
for ns in m3-"$slot" ctl-"$slot" hist-"$slot"; do
  record=$state/$ns.uid
  if [[ ! -s $record ]]; then
    uid=$(k create namespace "$ns" -o 'jsonpath={.metadata.uid}') || die "Namespace reservation failed for $ns. Check for a partial installation before retrying."
    [[ -n $uid ]] || die "Missing UID for $ns"
    (set -C; printf '%s\n' "$uid" > "$record")
  fi
  [[ $(k get namespace "$ns" -o 'jsonpath={.metadata.uid}') == "$(<"$record")" ]] || die "Replaced namespace: $ns"
done
k label namespace "m3-$slot" pod-security.kubernetes.io/enforce=restricted --overwrite
guest sudo bash -seu -- "$(<"$state/cluster-uid")" "$slot" <<'GUEST'
set -o pipefail
k() { k3s kubectl "$@"; }
[[ $(k get namespace kube-system -o 'jsonpath={.metadata.uid}') == "$1" ]]
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work" || exit
curl --retry 3 -fsSL https://get.helm.sh/helm-v4.2.3-linux-amd64.tar.gz -o helm.tar.gz
echo 'e9b88b4ee95b18c706839c28d3a0220e5bc470e9cd9262410c90793c45ff8b7c  helm.tar.gz' | sha256sum -c
tar xzf helm.tar.gz linux-amd64/helm
helm() { ./linux-amd64/helm "$@"; }
helm pull oci://ghcr.io/controlplaneio-fluxcd/charts/flux-operator --version 0.65.0
helm pull external-secrets --repo https://charts.external-secrets.io --version 1.2.1
sha256sum -c <<'CHECK'
0e696f83c9b24a0b9af8d623063b4313a244edd1717bdc3318392ffcba8ac9d0  flux-operator-0.65.0.tgz
25043d79c09501fad1c3e928dacd253bd10caa2f18319b95d5aea7c8ab10e2bb  external-secrets-1.2.1.tgz
CHECK
helm upgrade --install flux-operator ./flux-operator-0.65.0.tgz -n flux-system --create-namespace --wait --timeout=5m
k apply -f - <<'YAML'
apiVersion: fluxcd.controlplane.io/v1
kind: FluxInstance
metadata: {name: flux, namespace: flux-system}
spec:
  distribution: {version: "2.10.2", registry: ghcr.io/fluxcd, variant: upstream-alpine}
  components: [source-controller, kustomize-controller, helm-controller, notification-controller]
  cluster: {type: kubernetes, multitenant: true, networkPolicy: true, tenantDefaultServiceAccount: default}
YAML
k wait -n flux-system fluxinstance/flux --for=condition=ready --timeout=5m
helm upgrade --install external-secrets ./external-secrets-1.2.1.tgz -n external-secrets --create-namespace --wait --timeout=5m \
  --set "scopedNamespace=m3-$2,scopedRBAC=true,processPushSecret=false,processClusterPushSecret=false" \
  --set 'processClusterStore=false,processClusterExternalSecret=false,processClusterGenerator=false'
GUEST
check_cluster
# The inspection identity can only read the named objects used by m3ctl.
k apply -f - <<YAML
apiVersion: v1
kind: ServiceAccount
metadata: {name: pilot-inspector, namespace: ctl-$slot}
automountServiceAccountToken: false
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata: {name: m3forge-inspect-$slot}
rules:
- {nonResourceURLs: ["/version"], verbs: [get]}
- {apiGroups: [""], resources: [namespaces], resourceNames: [kube-system], verbs: [get]}
- {apiGroups: [""], resources: [nodes], resourceNames: [$vm], verbs: [get]}
- {apiGroups: [storage.k8s.io], resources: [storageclasses], resourceNames: [local-path], verbs: [get]}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata: {name: m3forge-inspect-$slot}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: ClusterRole, name: m3forge-inspect-$slot}
subjects: [{kind: ServiceAccount, name: pilot-inspector, namespace: ctl-$slot}]
YAML
for ns in flux-system external-secrets; do
  names=external-secrets
  if [[ $ns == flux-system ]]; then names='flux-operator, source-controller, kustomize-controller, helm-controller'; fi
  k apply -f - <<YAML
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {name: m3forge-inspect-$slot, namespace: $ns}
rules:
- {apiGroups: [apps], resources: [deployments], resourceNames: [$names], verbs: [get]}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {name: m3forge-inspect-$slot, namespace: $ns}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: Role, name: m3forge-inspect-$slot}
subjects: [{kind: ServiceAccount, name: pilot-inspector, namespace: ctl-$slot}]
YAML
done
check_cluster
