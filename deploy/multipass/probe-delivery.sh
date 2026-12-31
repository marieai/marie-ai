#!/usr/bin/env bash
# Verify Flux against private Git and OCI sources and optionally rehearse a fresh Blank installation.
set -euo pipefail
set +x
source "$(dirname "$0")/probe-common.sh"
[[ $# -le 1 ]] || die 'usage: ./probe-delivery.sh [--blank-chart|--blank-release|--blank-preflight|--blank-workspace]'
case ${1:-} in
  ''|--blank-chart) release=no ;;
  --blank-release|--blank-preflight|--blank-workspace) release=yes ;;
  *) die 'usage: ./probe-delivery.sh [--blank-chart|--blank-release|--blank-preflight|--blank-workspace]' ;;
esac
stop_provider() {
  if declare -F stop_bao >/dev/null; then stop_bao; fi
  if declare -F stop_git >/dev/null; then stop_git || return 1; fi
  if [[ -s $work/pins ]]; then
    (check_cluster) || return 1
    # shellcheck disable=SC2016 # Evaluated inside the owned guest.
    guest sudo bash -ec '
      mapfile -t pins
      for ref in "${pins[@]}"; do
        [[ $ref == "$1/deploy-bot/"* && ${ref#"$1/deploy-bot/"} =~ ^[a-z0-9-]+@sha256:[0-9a-f]{64}$ ]]
        if k3s crictl inspecti "$ref" >/dev/null 2>&1; then k3s crictl rmi "$ref" >/dev/null; fi
      done
    ' _ "$registry" < "$work/pins" || return 1
    guest sudo k3s crictl images -o json | jq -e --rawfile pins "$work/pins" '
      all(.images[].repoDigests[]?; . as $ref | ($pins|split("\n")|index($ref))==null)' >/dev/null
  fi
}
if [[ $release == yes ]]; then
  check_cluster
  workload=m3-${owner:0:6}
  workload_uid=$(<"$state/$workload.uid")
  history=hist-${owner:0:6}
  history_uid=$(<"$state/$history.uid")
  check_other_namespaces() {
    [[ $workload_uid =~ ^[a-f0-9-]{36}$ &&
       $(k get namespace "$workload" -o 'jsonpath={.metadata.uid}') == "$workload_uid" ]] ||
      die 'Workload namespace mismatch'
    [[ $history_uid =~ ^[a-f0-9-]{36}$ && $(k get namespace "$history" -o 'jsonpath={.metadata.uid}') == "$history_uid" ]] ||
      die 'History namespace mismatch'
  }
fi
begin_probe ctl Control secrets,gitrepositories,ocirepositories,kustomizations
archive=$state/tools/crane.tar.gz
checksum=0ab7a1d6932a213aed964ce97666c3077fe691c8606413674a8b3e0b9ec4cda0
if [[ ! -f $archive ]]; then
  mkdir -p "$state/tools"
  curl --proto '=https' --retry 2 --max-time 120 -fsSL \
    https://github.com/google/go-containerregistry/releases/download/v0.22.1/go-containerregistry_Linux_x86_64.tar.gz -o "$work/download"
  echo "$checksum  $work/download" | sha256sum -c --status
  mv "$work/download" "$archive"
fi
echo "$checksum  $archive" | sha256sum -c --status || die "Checksum mismatch: $archive"
tar -C "$work" -xzf "$archive" crane
source "$here/probe-git.sh"
dir="environments/m3-${owner:0:6}"
mkdir -p "$work/desired/$dir"
printf 'apiVersion: v1\nkind: ConfigMap\nmetadata: {name: %s}\n' "$id" > "$work/desired/$dir/marker.yaml"
git -C "$work/desired" add "$dir"
git -C "$work/desired" -c user.name=Pilot -c user.email=pilot@example.invalid commit -qm 'Test private Git delivery'
commit=$(git -C "$work/desired" rev-parse HEAD)
git_remote "$writer" push -q "--force-with-lease=refs/heads/$branch:$parent" "$repo" "$branch"
if git_remote "$writer" push -q "--force-with-lease=refs/heads/$branch:$parent" "$repo" "$parent:refs/heads/$branch" 2>"$work/lease"; then
  die 'Stale parent lease accepted'
fi
grep -q 'stale info' "$work/lease" || die 'Could not verify stale parent refusal'
denied() {
  local status
  status=$(http -o /dev/null -w '%{http_code}' "$@")
  [[ $status == 401 || $status == 403 ]] || die "Expected authentication denial, got HTTP $status"
}
denied "$repo/info/refs?service=git-upload-pack"
denied -H @<(printf 'Authorization: Basic %s\n' "$(printf '%s:%s' "$account" "$reader" | base64 -w0)") "$repo/info/refs?service=git-receive-pack"
if git_remote "$reader" push -q "$repo" "$branch:refs/heads/forbidden" &>/dev/null; then die 'Read-only Git token could push'; fi
[[ $(git_remote "$reader" ls-remote "$repo" "refs/heads/$branch" | cut -f1) == "$commit" ]]
echo "Git published $account/$repository on $branch at $commit, anonymous read and reader push denied"

# The same private account owns both the deployment repository and OCI packages.
publisher=$(token chart-publisher write:package)
puller=$(token chart-reader read:package)
mkdir "$work/chart" "$work/chart/templates" "$work/docker"
export HELM_REGISTRY_CONFIG="$work/registry.json" DOCKER_CONFIG="$work/docker"
if [[ $# == 1 ]]; then
  chart=m3-local-platform
  module=${STUDIO:-$(realpath "$here/../../../marie-studio")}/packages/m3ctl
  helm package "$module/../../deploy/helm/charts/m3forge" "$here/../helm/charts/marie" -d "$work/chart"
  (cd "$module" && GOWORK=off go run ./cmd/m3-publish-blank --marie "$work/chart"/marie-*.tgz \
    --studio "$work/chart"/m3forge-*.tgz --output "$work/$chart-0.1.0.tgz") > "$work/checksums.json"
else
  chart=pilot
  printf 'apiVersion: v2\nname: pilot\nversion: 0.1.0\n' > "$work/chart/Chart.yaml"
  cp "$work/desired/$dir/marker.yaml" "$work/chart/templates/marker.yaml"
  helm package "$work/chart" -d "$work" >/dev/null
fi
printf '%s' "$publisher" | helm registry login "$registry" --username "$account" --password-stdin --ca-file "$ca"
helm push "$work/$chart-0.1.0.tgz" "oci://$registry/$account" --ca-file "$ca" > "$work/push" 2>&1 || {
  echo 'Helm push failed' >&2; exit 1;
}
digest=$(awk '/^Digest: sha256:/ {print $2}' "$work/push")
[[ $digest =~ ^sha256:[0-9a-f]{64}$ ]] || die 'Missing Helm push digest'
if helm pull "oci://$registry/$account/$chart" --version 0.1.0 --ca-file "$ca" --registry-config "$work/anonymous.json" -d "$work/docker" >"$work/denied" 2>&1; then
  die 'Anonymous chart read succeeded'
fi
grep -Eqi '401|403|UNAUTHORIZED|DENIED' "$work/denied" || die 'Could not confirm anonymous chart denial'
if [[ $chart == m3-local-platform ]]; then
  printf '%s' "$puller" | helm registry login "$registry" --username "$account" --password-stdin --ca-file "$ca"
  mkdir "$work/pulled"
  helm pull "oci://$registry/$account/$chart@$digest" --ca-file "$ca" -d "$work/pulled"
  pulled=("$work/pulled"/*)
  [[ ${#pulled[@]} == 1 && -f ${pulled[0]} ]] || die 'Expected one retrieved chart layer'
  cmp "$work/$chart-0.1.0.tgz" "${pulled[0]}"
  echo "$(jq -er .archiveSHA256 "$work/checksums.json")  ${pulled[0]}" | sha256sum -c --status
  (cd "$module" && GOWORK=off M3_TEST_PLATFORM_CHART="${pulled[0]}" \
    go test ./internal/instance ./cmd/m3-publish-blank -run 'TestHostedRender|TestClaimBudget|TestBlankCandidate' -count=1)
fi
echo "Published private OCI chart $chart $digest"

check_slot
printf '%s' "$reader" | jq -Rs --arg username "$account" --arg name "$id-git" --rawfile ca "$ca" \
  '{apiVersion:"v1",kind:"Secret",metadata:{name:$name},stringData:{username:$username,password:., "ca.crt":$ca}}' |
  create_object /api/v1 secrets "$id-git"
printf '%s' "$puller" | jq -Rs --arg account "$account" --arg registry "$registry" --arg name "$id-oci" \
  '{apiVersion:"v1",kind:"Secret",metadata:{name:$name},type:"kubernetes.io/dockerconfigjson",
    stringData:{".dockerconfigjson":({auths:{($registry):{auth:(($account+":"+.)|@base64)}}}|tojson)}}' |
  create_object /api/v1 secrets "$id-oci"
api=/apis/source.toolkit.fluxcd.io/v1
create_object "$api" gitrepositories "$id" <<YAML
apiVersion: source.toolkit.fluxcd.io/v1
kind: GitRepository
metadata: {name: $id}
spec:
  interval: 30s
  url: $repo
  ref: {branch: "$branch"}
  secretRef: {name: $id-git}
YAML
create_object "$api" ocirepositories "$id" <<YAML
apiVersion: source.toolkit.fluxcd.io/v1
kind: OCIRepository
metadata: {name: $id}
spec:
  interval: 30s
  url: oci://$registry/$account/$chart
  ref: {digest: "$digest"}
  layerSelector:
    mediaType: application/vnd.cncf.helm.chart.content.v1.tar+gzip
    operation: copy
  secretRef: {name: $id-oci}
  certSecretRef: {name: $id-git}
YAML
guest sudo k3s kubectl -n "$ns" wait --for=condition=Ready "gitrepository/$id" "ocirepository/$id" --timeout=90s
rev=$(k -n "$ns" get gitrepository "$id" -o 'jsonpath={.status.artifact.revision}')
artifact=$(k -n "$ns" get ocirepository "$id" -o 'jsonpath={.status.artifact.revision}')
[[ $rev == "$branch@sha1:$commit" ]] || die "Unexpected Flux Git revision $rev"
[[ $artifact == "$digest" || $artifact == *"@$digest" ]] || die "Unexpected Flux OCI revision $artifact"
check_slot
echo 'Flux fetched the exact Git commit and OCI chart digest'

# Pull the probe image or the actual Forge build through K3s without running it.
printf '%s' "$publisher" | jq -Rs --arg account "$account" --arg registry "$registry" \
  '{auths:{($registry):{auth:(($account+":"+.)|@base64)}}}' > "$DOCKER_CONFIG/config.json"
if [[ $release == yes ]]; then
  source "$here/probe-release.sh"
  source "$here/probe-admission.sh"
  jq -er '.[] | sub(":pilot@";"@")' "$work/images.json" > "$work/pins"
  [[ $(wc -l < "$work/pins") == 13 ]]
else
  tar -C "$work/desired/$dir" -cf "$work/layer.tar" marker.yaml
  tag=$registry/$account/$id:pilot
  SSL_CERT_FILE="$ca" "$work/crane" append --oci-empty-base -f "$work/layer.tar" -t "$tag" >/dev/null
  image_digest=$(SSL_CERT_FILE="$ca" "$work/crane" digest "$tag")
  [[ $image_digest =~ ^sha256:[0-9a-f]{64}$ ]] || die 'Missing image digest'
  echo "$registry/$account/$id@$image_digest" > "$work/pins"
fi
check_slot
{
  base64 -w0 "$ca"
  printf '\n'
  printf '%s:%s' "$account" "$puller" | base64 -w0
  printf '\n'
  cat "$work/pins"
} | guest sudo bash -c "$(<"$here/check-pull.sh")" _ "$owner" "$(<"$state/cluster-uid")" "$registry" "$id"
check_slot
guest sudo test ! -e "/var/lib/rancher/k3s/agent/etc/containerd/certs.d/$registry" || die 'Test registry trust directory still present'
if [[ ${1:-} == --blank-preflight || ${1:-} == --blank-workspace ]]; then
  source "$here/probe-workspace.sh"
fi
