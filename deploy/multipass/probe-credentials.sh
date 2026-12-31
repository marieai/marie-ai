#!/usr/bin/env bash
# Run a bounded OpenBao -> External Secrets rehearsal on an empty pilot slot.
set -euo pipefail
set +x
source "$(dirname "$0")/probe-common.sh"
[[ $# == 0 || ( $# == 1 && $1 == --restore-snapshot ) ]] ||
  die 'usage: ./probe-credentials.sh [--restore-snapshot]'
stop_provider() { stop_bao; }
begin_probe m3 Workload pods,secrets,secretstores,externalsecrets
workload=$ns
workload_uid=$uid
source "$here/probe-bao.sh"
jq -n --arg target "$vm" --arg id "$id" --arg ns "$ns" --arg uid "$uid" \
  '{target:$target,organization:$id,namespace:$ns,namespaceUID:$uid,release:$id,store:$id,environment:$id,operation:$id,generation:1}' > "$work/binding"
credentials() {
  SSL_CERT_FILE="$work/ca.crt" NO_PROXY="$bridge" BAO_ADDR="$url" BAO_TOKEN="$writer" \
    "$m3ctl" environment credentials --binding "$work/binding" --journal "$work/journal" "$@"
}
purposes=(db storage admin runner rabbitmq valkey gitea clickhouse studio)
record_digest() {
  local purpose
  for purpose in "${purposes[@]}"; do
    request "$reader" -f "$url/v1/secret/data/$prefix/$purpose" |
      jq -ecS '.data | select(.metadata.version==1 and (.data|length)>0)' || return 1
  done | sha256sum
}
if [[ ${1:-} == --restore-snapshot ]]; then
  # A cold, empty copy preserves the test seal keys. No forced restore or
  # user-supplied backup, endpoint or provider data directory is accepted.
  stop_bao
  cp -a "$work/data" "$work/empty"
  start_bao
  unseal
fi
credentials --initialize > "$work/projections"
if [[ ${1:-} == --restore-snapshot ]]; then
  before=$(record_digest)
  request "$root" -f "$url/v1/sys/storage/raft/snapshot" -o "$work/backup"
  [[ -s $work/backup ]]
fi
stop_bao
if [[ ${1:-} == --restore-snapshot ]]; then
  mv "$work/data" "$work/original"
  mv "$work/empty" "$work/data"
fi
start_bao
unseal
if [[ ${1:-} == --restore-snapshot ]]; then
  check_slot
  for purpose in "${purposes[@]}"; do
    [[ $(request "$reader" -o /dev/null -w '%{http_code}' "$url/v1/secret/data/$prefix/$purpose") == 404 ]]
  done
  echo 'Confirmed nine missing records on the empty copy'
  request "$root" -f -H 'Content-Type: application/octet-stream' --data-binary "@$work/backup" \
    "$url/v1/sys/storage/raft/snapshot" >/dev/null
  for _ in {1..30}; do
    if request "$reader" -f "$url/v1/secret/data/$prefix/db" &>/dev/null; then break; fi
    sleep 1
  done
  after=$(record_digest)
  [[ $after == "$before" ]] || die 'Recovered credential records changed'
  echo 'Restored all nine versioned records from the Raft snapshot'
fi
credentials > "$work/resumed"
cmp -s "$work/projections" "$work/resumed" || die 'Changed projections after restart'
# Validate every issued version, including the extra Studio references.
sed '/^---$/d' "$work/projections" | jq -se --arg ns "$ns" --arg id "$id" --arg prefix "$prefix/" '
  length == 9 and ([.[].metadata.name]|unique|length)==9 and
  all(.[]; .kind=="ExternalSecret" and .metadata.namespace==$ns and
    .spec.secretStoreRef.name==$id and .spec.secretStoreRef.kind=="SecretStore" and
    (.metadata.name|startswith($id+"-")) and .metadata.name==.spec.target.name and
    .spec.target.creationPolicy=="Owner" and (.spec.data|length)>0 and
    all(.spec.data[].remoteRef; .version=="1" and (.key|startswith($prefix))))
  ' >/dev/null
# A pinned read alone would miss an accidental newer version.
for purpose in "${purposes[@]}"; do
  request "$reader" -f "$url/v1/secret/data/$prefix/$purpose" | jq -e '.data.metadata.version == 1' >/dev/null
done
echo 'Nine version-pinned projections unchanged after OpenBao restart'
deny() {
  local role=$1; shift
  [[ $(request "$role" -o /dev/null -w '%{http_code}' "$@") == 403 ]] || die 'Expected a provider access denial'
}
other="$url/v1/secret/data/m3forge/$vm/$id/other-namespace/db"
deny "$reader" "$other"
deny "$writer" "$other"
deny "$writer" -d '{}' "$other"
deny "$reader" -d '{}' "$url/v1/secret/data/$prefix/db"
echo 'Cross-slot access and reader writes denied'

bind_bao
names=()
while read -r projection; do
  name=$(jq -er '.metadata.name' <<< "$projection")
  create_object "$api" externalsecrets "$name" <<< "$projection"
  names+=("externalsecret/$name")
done < <(sed '/^---$/d' "$work/projections" | jq -c '.')
[[ ${#names[@]} == 9 ]]
guest sudo k3s kubectl -n "$ns" wait --for=condition=Ready "${names[@]}" --timeout=90s
# Compare without sending the projected Kubernetes Secret back to the operator.
expected=$(request "$reader" -f "$url/v1/secret/data/$prefix/db?version=1" |
  jq -jer '.data.data.password | select(length>0) | @base64' | sha256sum)
# shellcheck disable=SC2016 # The two positional arguments belong to the guest shell.
observed=$(guest bash -o pipefail -c 'sudo k3s kubectl -n "$1" get secret "$2" -o jsonpath="{.data.password}" | sha256sum' \
  _ "$ns" "$id-marie-sandbox-db")
[[ $expected == "$observed" ]] || die 'Projected database credential mismatch'
check_slot
echo 'ESO delivered all nine Secrets over TLS and the database value matched'
