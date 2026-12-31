#!/usr/bin/env bash
# Build the immutable x86_64 guest from the sandbox OCI image.
set -euo pipefail
umask 077
out=$(realpath -m "${1:?usage: build-image.sh PRIVATE_OUTPUT_DIRECTORY}")
if [[ "${2:-}" != --sandbox ]]; then
    echo 'Usage: build-image.sh OUTPUT --sandbox IMAGE PROFILE' >&2
    exit 2
fi
image=${3:?supply the approved sandbox linux/amd64 OCI image}
profile=${4:?supply the sandbox profile name}
if [[ "$image" != *@sha256:* && "$image" != sha256:* ]]; then
    image=$(docker image inspect --format '{{.Id}}' -- "$image")
fi
[[ "$image" =~ ^([a-zA-Z0-9./:_-]+@)?sha256:[0-9a-f]{64}$ ]]
[[ "$profile" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$ ]]
mkdir -p "$out"
if test -n "$(ls -A "$out")"; then
    echo 'Output directory must be empty' >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$src/../.." && pwd)
stage=$(mktemp -d)
container=
cleanup() {
    if [[ -n "$container" ]]; then docker rm "$container" >/dev/null; fi
    rm -rf -- "$stage"
}
trap cleanup EXIT
fetch() {
    curl --fail --silent --show-error --location --retry 2 -o "$2" "$1"
    echo "$3  $2" | sha256sum --check --status
}
if [[ -n "${MARIE_FIRECRACKER_CACHE:-}" ]]; then
    cp "$MARIE_FIRECRACKER_CACHE"/{kernel,firecracker,jailer} "$out/"
    (cd "$out" && sha256sum --check --status <<'DIGESTS'
ac04d058115f86026dc74018f3c9593eb05a0344f5c25c88e445b2e72b937832  kernel
b33f46cd6d88834cf6a4f8d184f08f219809c636236bffd286d233a60602a2ba  firecracker
ddadbaa15b5c942271a83b7040ca7259c8ccf92a9e08d44cce0b86fa407ba460  jailer
DIGESTS
    )
else
    fc=firecracker-v1.18.0-x86_64
    release=release-v1.18.0-x86_64
    fetch "https://github.com/firecracker-microvm/firecracker/releases/download/v1.18.0/$fc.tgz" "$stage/fc.tgz" 1ac8eec866dd5eea14efecf6323e22b23eea24054545338a5b34bc5bca6623cd
    tar xOf "$stage/fc.tgz" "$release/$fc" > "$out/firecracker"
    tar xOf "$stage/fc.tgz" "$release/jailer-v1.18.0-x86_64" > "$out/jailer"
    chmod 500 "$out/firecracker" "$out/jailer"
    fetch https://s3.amazonaws.com/spec.ccfc.min/firecracker-ci/20261202-5d68cf7f7993-0/x86_64/vmlinux-6.1.188 "$out/kernel" ac04d058115f86026dc74018f3c9593eb05a0344f5c25c88e445b2e72b937832
fi
root="$stage/root"
if [[ "$image" == sha256:* ]]; then
    [[ "$(docker image inspect "$image" --format '{{.Id}} {{.Architecture}}')" == "$image amd64" ]]
else
    docker pull --platform linux/amd64 "$image" >/dev/null
fi
container=$(docker create --platform linux/amd64 "$image")
mkdir -p "$root"
docker export "$container" | tar --no-same-owner --same-permissions -xf - -C "$root"
# Root-owned SquashFS entries must never retain container setuid or setgid bits.
find "$root" -type f -perm /6000 -exec chmod ug-s {} +
test -x "$root/opt/box/box"
test -d "$root/opt/runtime"
test -f "$root/opt/workloads/wasm/node.wasm"
mkdir -p "$root"/{mnt/work,app/deploy/firecracker,app/deploy/marie_sandbox}
cp "$src/sandbox_channel.py" "$root/app/deploy/firecracker/"
install -D -m 444 "$repo/marie/organization_paths.py" "$root/app/marie/organization_paths.py"
cp "$src"/../marie_sandbox/{guest.py,protocol.py,workload_contract.py,runner.py,agent_package.py,model_contract.py,tool_contract.py} "$root/app/deploy/marie_sandbox/"
if [[ -f "$root/usr/local/bin/marie-plugin-daemon" ]]; then
    test -d "$root/opt/marie/plugins"
    cp "$src"/../marie_sandbox/plugin_handler.py "$root/app/deploy/marie_sandbox/"
    printf '%s\n' "${MARIE_SANDBOX_PLUGIN_VERIFY_KEY:?missing public verification key}" > "$root/opt/marie/plugin-verification.pub"
    if [[ ! -d "$root/opt/runtime/lib/python3.12/site-packages/cryptography" ]]; then
        test -d "$root/opt/agent/lib/python3.12/site-packages/cryptography"
        echo '/opt/agent/lib/python3.12/site-packages' > "$root/opt/runtime/lib/python3.12/site-packages/agent.pth"
        chmod 444 "$root/opt/runtime/lib/python3.12/site-packages/agent.pth"
    fi
    chmod 444 "$root/opt/marie/plugin-verification.pub"
fi
install -m 644 "$repo/packages/marie-agent/src/marie/agent_composition.py" "$root/opt/agent/lib/python3.12/site-packages/marie/"
install -m 644 "$repo/packages/marie-agent/src/marie/agent/__init__.py" "$root/opt/agent/lib/python3.12/site-packages/marie/agent/"
install -m 644 "$repo"/packages/marie-agent/src/marie/agent/{definition,package_runner,repository_tools,turn_session}.py \
    "$root/opt/agent/lib/python3.12/site-packages/marie/agent/"
install -d -m 755 "$root/opt/agent/lib/python3.12/site-packages/marie/agent/runtime"
install -m 644 "$repo"/packages/marie-agent/src/marie/agent/runtime/{__init__,__main__}.py \
    "$root/opt/agent/lib/python3.12/site-packages/marie/agent/runtime/"
install -D -m 644 "$src/../marie_sandbox/profiles/default/agent.py" "$root/opt/workloads/default/agent.py"
install -m 644 "$repo"/packages/marie-agent/src/marie/agent/tools/filesystem/{file_edit,file_read,file_write,shell}.py \
    "$root/opt/agent/lib/python3.12/site-packages/marie/agent/tools/filesystem/"
install -d -m 755 "$root/opt/workloads/repository-agent"
install -m 644 "$src"/../marie_sandbox/profiles/repository-agent/{box.toml,launch.py,policy.dw} "$root/opt/workloads/repository-agent/"
install -m 644 "$src"/../marie_sandbox/profiles/python/{agent.toml,skills.toml,run.py} "$root/opt/workloads/python/"
for contract in "$src"/../marie_sandbox/profiles/*/contract.py; do
    module_dir=$(basename "$(dirname "$contract")")
    install -D -m 444 "$contract" "$root/app/deploy/marie_sandbox/profiles/$module_dir/contract.py"
done
install -m 755 "$src/sandbox-init" "$root/init"
if [[ "$profile" == local-repository-agent ]]; then
    install -m 444 "$src/model_relay.py" "$root/app/deploy/firecracker/"
    # Box intercepts the virtual hostname. Only the request body crosses vsock.
    config="$root/opt/workloads/repository-agent/box.toml"
    sed -i 's|model.example.org/v1/chat/completions|model.example.org|; /^secret.ref/d; /^\[agent.env\]/a OPENAI_API_KEY = "local-relay"' "$config"
    cat >> "$config" <<'TOML'

[[egress.model.backends]]
url = "http://127.0.0.1:8765"
TOML
elif [[ "$profile" == sandbox-canary ]]; then
    cp "$repo/tests/integration/agent/firecracker/sandbox_canary.py" "$root/app/deploy/"
    sed -i 's/deploy.marie_sandbox.guest/deploy.sandbox_canary/' "$root/init"
    for workload in default invoice repository-agent; do
        sed -i 's|model.example.org/v1/chat/completions|model.example.org|; /^secret.ref/d; /^\[agent.env\]/a OPENAI_API_KEY = "synthetic-only"' "$root/opt/workloads/$workload/box.toml"
        cat >> "$root/opt/workloads/$workload/box.toml" <<'TOML'

[[egress.model.backends]]
url = "http://127.0.0.1:8765"
TOML
    done
    cat >> "$root/opt/workloads/wasm/box.toml" <<'TOML'

[egress.fixture]
destinations = ["api.example.org"]
[[egress.fixture.backends]]
url = "http://127.0.0.1:8765"
TOML
fi
chmod 755 "$root"
chmod -R a+rX "$root/app/deploy" "$root/mnt"
# Precompile immutable dependencies. Agent packages still arrive per invocation.
python=python3
if [[ -x "$repo/.venv/bin/python" ]]; then python="$repo/.venv/bin/python"; fi
if [[ -d "$root/opt/agent/lib/python3.12/site-packages" ]]; then
    compiler="$python"
    if ! "$compiler" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
        compiler=python3.12
    fi
    # The guest drops to uid 1000. Keep only the bytecode world readable.
    (umask 022; "$compiler" -m compileall -q -j 2 --invalidation-mode unchecked-hash -s "$root" -p / \
        "$root/opt/agent/lib/python3.12/site-packages" \
        "$root/opt/runtime/lib/python3.12/site-packages" "$root/usr/lib/python3.12" "$root/app")
fi
mksquashfs "$root" "$out/rootfs" -noappend -all-root -no-xattrs -processors 2 -comp zstd -mkfs-time 0 -all-time 0 -no-progress >/dev/null
(cd "$out" && sha256sum kernel rootfs firecracker jailer > SHA256SUMS)

(cd "$repo" && "$python" -m deploy.firecracker.profile "$out" --sandbox "$profile")
(cd "$repo" && "$python" -m deploy.marie_sandbox.release "$out/releases/$profile.json" \
    --firecracker "$out" --opt "$root/opt")
echo "Sandbox release ready: $out/releases/$profile.json"
