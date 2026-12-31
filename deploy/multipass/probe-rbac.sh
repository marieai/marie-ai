#!/usr/bin/env bash
: "${ns:?}"
rbac=/apis/rbac.authorization.k8s.io/v1
# Generate RBAC manifests with client dry runs in the guest. Track each UID.
make_account() {
  k -n "$ns" create serviceaccount "$1" --dry-run=client -o json |
    create_object /api/v1 serviceaccounts "$1"
}
grant() {
  local namespace=$1 role=$2 sa=$3 verbs=$4 types=$5
  k -n "$namespace" create role "$role" --verb="$verbs" --resource="$types" --dry-run=client -o json |
    create_object "$rbac" roles "$role" "$namespace"
  k -n "$namespace" create rolebinding "$role" --role="$role" --serviceaccount="$ns:$sa" --dry-run=client -o json |
    create_object "$rbac" rolebindings "$role" "$namespace"
}
