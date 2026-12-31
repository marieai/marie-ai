#!/usr/bin/env bash
# Prepare a private TLS origin with separate repository grants.
: "${bridge:?}" "${work:?}" "${id:?}"
container=
stop_git() {
  if [[ -n $container ]]; then
    docker stop --timeout 10 "$container" >/dev/null
  fi
}
image=gitea/gitea@sha256:fee0e5e55da6d2d11186bf39023a772fe63d9deffc0a83283e3d8e5d11c2716a
# Deliberately exercise a destination different from the k3d worker defaults.
account=deploy-bot
repository=platform-state
branch=pilot/cluster-a
registry=$bridge:18301
url=https://$registry
export NO_PROXY=$bridge no_proxy=$bridge
mkdir "$work/tls"
ca=$work/tls/ca.crt
openssl req -x509 -newkey rsa:3072 -nodes -days 1 -subj "/CN=$bridge" \
  -addext "subjectAltName=IP:$bridge,IP:127.0.0.1" -keyout "$work/tls/server-private" -out "$ca" 2>/dev/null
container=$(docker run -d --rm --log-driver=none --name "m3-gitea-$id" \
  -p "$bridge:18301:3000" --mount "type=bind,src=$work/tls,dst=/tls,readonly" \
  -e USER_UID="$(id -u)" -e USER_GID="$(id -g)" -e SSL_CERT_FILE=/tls/ca.crt \
  -e GITEA__server__ROOT_URL="$url/" -e GITEA__server__PROTOCOL=https \
  -e GITEA__server__LOCAL_ROOT_URL=https://127.0.0.1:3000/ \
  -e GITEA__server__CERT_FILE=/tls/ca.crt -e GITEA__server__KEY_FILE=/tls/server-private \
  -e GITEA__security__INSTALL_LOCK=true -e GITEA__server__DISABLE_SSH=true \
  -e GITEA__service__DISABLE_REGISTRATION=true -e GITEA__service__DEFAULT_USER_VISIBILITY=private \
  -e GITEA__service__REQUIRE_SIGNIN_VIEW=true -e GITEA__database__DB_TYPE=sqlite3 "$image")
http() { curl -q --cacert "$ca" --max-time 15 --noproxy '*' -sS "$@"; }
for _ in {1..45}; do
  if http -f "$url/api/healthz" &>/dev/null; then break; fi
  sleep 1
done
http -f "$url/api/healthz" >/dev/null
admin() { docker exec -u git "$container" gitea admin user "$@"; }
admin create --username "$account" --email deploy-bot@example.invalid --random-password --must-change-password=false >/dev/null
token() {
  admin generate-access-token --username "$account" --token-name "$1" --scopes "$2" --raw | tr -d '\n'
}
bootstrap=$(token bootstrap write:user,write:repository)
http -f -H @<(printf 'Authorization: token %s\n' "$bootstrap") -H 'Content-Type: application/json' \
  -d "$(jq -nc --arg name "$repository" --arg branch "$branch" '{name:$name,private:true,default_branch:$branch,auto_init:false}')" \
  "$url/api/v1/user/repos" | jq -e --arg full "$account/$repository" '.private and .full_name==$full' >/dev/null
unset bootstrap
echo 'Private deployment repository created on isolated Gitea'
writer=$(token git-publisher write:repository)
# shellcheck disable=SC2034
reader=$(token git-reader read:repository)
repo=$url/$account/$repository.git
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0 GIT_SSL_CAINFO="$ca"
unset GIT_SSL_NO_VERIFY GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
git_remote() {
  local header
  header=$(printf '%s:%s' "$account" "$1" | base64 -w0)
  shift
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.extraHeader GIT_CONFIG_VALUE_0="Authorization: Basic $header" \
    git -C "$work/desired" -c http.followRedirects=false "$@"
}
git init -q -b "$branch" "$work/desired"
git -C "$work/desired" -c user.name=Pilot -c user.email=pilot@example.invalid commit -qm 'Initialize private branch' --allow-empty
# shellcheck disable=SC2034
parent=$(git -C "$work/desired" rev-parse HEAD)
git_remote "$writer" push -q "$repo" "$branch"
