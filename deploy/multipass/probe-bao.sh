#!/usr/bin/env bash
# Shared by the direct credential and managed publication rehearsals.
: "${bridge:?}" "${work:?}" "${id:?}" "${state:?}" "${vm:?}" "${workload:?}" "${workload_uid:?}"
pid=
bao_lifetime=10m
if [[ ${1:-} == --blank-workspace ]]; then bao_lifetime=120m; fi
stop_bao() {
  if [[ -n $pid ]]; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" || true
    pid=
  fi
}
url=https://$bridge:18200
m3ctl=${M3CTL:-m3ctl}
command -v "$m3ctl" >/dev/null || die 'Set M3CTL to the built m3ctl executable'
mkdir -p "$state/tools" "$work/data"
bao_archive=$state/tools/bao.tar.gz
bao_digest=07da74902ea02b35acf06dd5e446e02fd8dd982f82ca06a0ae6c4e27a38d0cd4
if [[ ! -f $bao_archive ]]; then
  curl --proto '=https' --retry 2 --max-time 120 -fsSL \
    https://github.com/openbao/openbao/releases/download/v2.7.4/openbao_2.7.4_linux_amd64.tar.gz -o "$work/download"
  echo "$bao_digest  $work/download" | sha256sum -c --status
  mv "$work/download" "$bao_archive"
fi
echo "$bao_digest  $bao_archive" | sha256sum -c --status || die "Checksum mismatch: $bao_archive"
tar -C "$work" -xzf "$bao_archive" bao
openssl req -x509 -newkey rsa:3072 -nodes -days 1 -subj "/CN=$bridge" -addext "subjectAltName=IP:$bridge" \
  -keyout "$work/tls-private" -out "$work/ca.crt" 2>/dev/null
cat > "$work/server.hcl" <<HCL
disable_mlock = true
api_addr = "$url"
cluster_addr = "https://127.0.0.1:18201"
storage "raft" {
  path = "$work/data"
  node_id = "$id"
}
listener "tcp" {
  address = "$bridge:18200"
  cluster_address = "127.0.0.1:18201"
  tls_cert_file = "$work/ca.crt"
  tls_key_file = "$work/tls-private"
}
HCL
# Keep the token off the command line and never print API error bodies.
request() {
  local token=$1; shift
  curl -q --noproxy '*' --cacert "$work/ca.crt" --max-time 10 -sS \
    --header @<(printf 'X-Vault-Token: %s\n' "$token") "$@"
}
post() {
  request "$root" -f -H "Content-Type: application/json" --data-binary @- "$url/v1/$1" || { echo "OpenBao request failed at $1" >&2; return 1; }
}
start_bao() {
  env -i PATH="$PATH" HOME="$work" timeout -k 15s "$bao_lifetime" "$work/bao" server -config="$work/server.hcl" 9>&- >"$work/server.log" 2>&1 &
  pid=$!
  for _ in {1..40}; do
    kill -0 "$pid" 2>/dev/null || die 'OpenBao exited during startup'
    if request '' -f "$url/v1/sys/seal-status" &>/dev/null; then return; fi
    sleep 0.5
  done
  die 'OpenBao TLS endpoint did not become ready'
}
unseal() {
  jq -c '{key:.keys_base64[0]}' <<< "$bootstrap" | post sys/unseal | jq -e '.sealed==false' >/dev/null
  for _ in {1..30}; do
    if request "$root" -f "$url/v1/sys/health" &>/dev/null; then return; fi
    sleep 1
  done
  die 'OpenBao did not become active'
}
root=
start_bao
bootstrap=$(echo '{"secret_shares":1,"secret_threshold":1}' | post sys/init)
root=$(jq -er '.root_token' <<< "$bootstrap")
unseal
echo '{"type":"kv","options":{"version":"2"}}' | post sys/mounts/secret >/dev/null
# A new KV v2 mount can still be initializing after the mount request returns.
for _ in {1..30}; do
  if request "$root" "$url/v1/secret/config" | jq -e '.data.cas_required == false' >/dev/null; then break; fi
  sleep 1
done
echo '{"cas_required":true}' | post secret/config >/dev/null
request "$root" -f "$url/v1/secret/config" | jq -e '.data.cas_required == true' >/dev/null
echo "OpenBao KV v2 active with compare-and-set required"
prefix=m3forge/$vm/$id/$workload_uid
issue_token() {
  local role=$1 capabilities=$2
  jq -n --arg path "secret/data/$prefix/*" --arg caps "$capabilities" \
    '{policy:("path \""+$path+"\" { capabilities = "+$caps+" }")}' | post "sys/policies/acl/$role" >/dev/null
  jq -n --arg role "$role" --arg ttl "$bao_lifetime" '{policies:[$role],ttl:$ttl,explicit_max_ttl:$ttl}' |
    post auth/token/create | jq -er '.auth.client_token'
}
# shellcheck disable=SC2034
writer=$(issue_token writer '["read","create","update"]')
reader=$(issue_token reader '["read"]')

bind_bao() {
check_slot
printf '%s' "$reader" | jq -Rs --arg name "$id" \
  '{apiVersion:"v1",kind:"Secret",metadata:{name:$name},stringData:{token:.}}' |
  create_object /api/v1 secrets "$id" "$workload"
api=/apis/external-secrets.io/v1
create_object "$api" secretstores "$id" "$workload" <<YAML
apiVersion: external-secrets.io/v1
kind: SecretStore
metadata: {name: $id}
spec:
  provider:
    vault:
      server: $url
      caBundle: $(base64 -w0 "$work/ca.crt")
      path: secret
      version: v2
      auth:
        tokenSecretRef: {name: $id, key: token}
YAML
guest sudo k3s kubectl -n "$workload" wait --for=condition=Ready "secretstore/$id" --timeout=60s
}
