#!/usr/bin/env bash
# Inject the approved release into a fresh copy of a prepared ARM64 boot disk.
set -euo pipefail
umask 077
base=${1:?usage: build-guest.sh BASE_RAW BASE_SHA256 IMAGE OUTPUT_RAW SIGNER_FINGERPRINT}
digest=${2:?missing base digest}
image=$(docker image inspect --format '{{.Id}}' -- "${3:?missing approved local image}")
out=${4:?missing output}
signer=${5:?missing signing fingerprint}
[[ "$digest" =~ ^[0-9a-f]{64}$ && "$image" =~ ^sha256:[0-9a-f]{64}$ && "$signer" =~ ^[A-F0-9]{40,64}$ ]]
[[ ! -e "$out" && ! -e "$out.sig" && ! -e "$out.release" ]]
[[ "$(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image")" == "$image arm64" ]]
echo "$digest  $base" | sha256sum --check --status
command -v virt-customize >/dev/null
command -v gpg >/dev/null
stage=$(mktemp -d)
container=$(docker create --platform linux/arm64 "$image")
trap 'docker container rm "$container" >/dev/null' EXIT
mkdir -p "$stage/root/"{etc/systemd/system/multi-user.target.wants,usr/local/bin}
docker cp "$container:/app" "$stage/root/app"
docker cp "$container:/opt" "$stage/root/opt"
test -f "$stage/root/app/marie_sandbox/gce/channel.py"
test -x "$stage/root/opt/box/box"
if [[ -d "$stage/root/opt/marie/plugins" ]]; then
    docker cp "$container:/usr/local/bin/marie-plugin-daemon" "$stage/root/usr/local/bin/"
    printf 'MARIE_SANDBOX_PLUGIN_VERIFY_KEY=%s\n' "${MARIE_SANDBOX_PLUGIN_VERIFY_KEY:?missing public key}" > "$stage/root/etc/marie-sandbox.conf"
fi
cat > "$stage/root/etc/systemd/system/marie-sandbox.service" <<'UNIT'
[Unit]
After=network-online.target
Wants=network-online.target
[Service]
User=ubuntu
WorkingDirectory=/app
EnvironmentFile=-/etc/marie-sandbox.conf
ExecStart=/opt/runtime/bin/python -B -m marie_sandbox.gce.channel
Restart=no
RuntimeMaxSec=305
PrivateTmp=true
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
UNIT
ln -s ../marie-sandbox.service "$stage/root/etc/systemd/system/multi-user.target.wants/"
chmod -R a+rX "$stage/root/app" "$stage/root/opt" "$stage/root/usr" "$stage/root/etc/systemd"
tar --owner=0 --group=0 -C "$stage/root" -cf "$stage/release.tar" app opt usr etc
cp --reflink=auto --sparse=always --no-clobber "$base" "$out"
virt-customize --no-network --format raw -a "$out" --tar-in "$stage/release.tar:/"
printf 'base=%s\nimage=%s\ndisk=%s\n' "$digest" "$image" "$(sha256sum "$out" | cut -d' ' -f1)" > "$out.release"
gpg --batch --local-user "$signer" --output "$out.sig" --detach-sign "$out.release"
gpg --verify "$out.sig" "$out.release"
