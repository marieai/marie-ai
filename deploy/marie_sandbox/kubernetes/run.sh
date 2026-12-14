#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --render IMAGE@sha256:DIGEST amd64|arm64" >&2
  echo "       $0 --check|--run IMAGE@sha256:DIGEST amd64|arm64 CONTEXT NAMESPACE" >&2
  exit 2
}

case "${1:-}" in
  --render) [[ $# == 3 ]] || usage ;;
  --check|--run) [[ $# == 5 && -n $4 && -n $5 ]] || usage ;;
  *) usage ;;
esac
image=$2
arch=$3
[[ $image =~ ^[a-z0-9][a-z0-9._:/-]*@sha256:[0-9a-f]{64}$ ]] || usage
[[ $arch == amd64 || $arch == arm64 ]] || usage
manifest=$(sed -e "s|MARIE_IMAGE|$image|" -e "s|ARCHITECTURE|$arch|" "$(dirname "$0")/job.yaml")
if [[ $1 == --render ]]; then
  printf '%s\n' "$manifest"
  exit 0
fi

context=$4
namespace=$5
kube() {
  kubectl --request-timeout=20s --context="$context" --namespace="$namespace" "$@"
}
command -v jq >/dev/null || { echo "Install jq first" >&2; exit 2; }

check_pod() {
  if ! jq -e --arg image "$image" --arg arch "$arch" '
    .hostUsers == false and .automountServiceAccountToken == false and
    .nodeSelector["kubernetes.io/arch"] == $arch and
    (.containers | length) == 1 and (.initContainers | length) == 0 and
    (.containers[0] | .name == "sandbox" and .image == $image and
      (.securityContext | .procMount == "Unmasked" and .seccompProfile.type == "Unconfined" and
       .runAsNonRoot and .runAsUser == 1000 and .runAsGroup == 1000 and
       .allowPrivilegeEscalation == false and .privileged != true and
       .readOnlyRootFilesystem and .capabilities.drop == ["ALL"] and
       (.capabilities.add | length) == 0))
  ' >/dev/null; then
    echo "Unexpected $1 settings. Check admission mutations and support for hostUsers, procMount and seccomp." >&2
    if [[ $1 != "Job dry-run" ]]; then
      kube delete job "$name" --wait=false >&2
    fi
    return 1
  fi
}

preview=$(kube create --dry-run=server -f - -o json <<<"$manifest")
jq '.spec.template.spec' <<<"$preview" | check_pod "Job dry-run"
echo "Job admission check passed"
if [[ $1 == --check ]]; then exit 0; fi

job=$(kube create -f - -o json <<<"$manifest")
name=$(jq -er '.metadata.name' <<<"$job")
uid=$(jq -er '.metadata.uid' <<<"$job")
echo "Created job/$name"
jq '.spec.template.spec' <<<"$job" | check_pod "Job"
selector="batch.kubernetes.io/controller-uid=$uid"
for ((i=0; i<105; i++)); do
  pods=$(kube get pods -l "$selector" -o json)
  count=$(jq '.items | length' <<<"$pods")
  if ((count > 1)); then
    echo "Unexpected replacement Pod for job/$name" >&2
    exit 1
  elif ((count == 1)); then
    jq '.items[0].spec' <<<"$pods" | check_pod "Pod"
    pod=$(jq -er '.items[0].metadata.name' <<<"$pods")
    case $(jq -r '.items[0].status.phase' <<<"$pods") in
      Succeeded)
        result=$(kube logs "$pod" -c sandbox)
        printf '%s\n' "$result"
        jq -es '. == [{"text":"42","controller_file":"inaccessible"}]' <<<"$result" >/dev/null
        exit 0 ;;
      Failed) kube logs "$pod" -c sandbox >&2; break ;;
    esac
  fi
  sleep 2
done
echo "Check job/$name and its Pod events before the TTL expires" >&2
exit 1
