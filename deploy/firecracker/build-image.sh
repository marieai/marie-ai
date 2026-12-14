#!/usr/bin/env bash
# Build an immutable x86_64 feasibility image without mounting host filesystems.
set -euo pipefail
umask 077
out=$(realpath -m "${1:?usage: build-image.sh PRIVATE_OUTPUT_DIRECTORY}")
case "${2:-}" in
    "") example=false ;;
    --invoice-example) example=true ;;
    --sandbox)
        image=${3:?supply the approved sandbox linux/amd64 OCI image}
        profile=${4:?supply the signed sandbox profile name}
        # Resolve a local tag once, before exporting the immutable image.
        if [[ "$image" != *@sha256:* && "$image" != sha256:* ]]; then
            image=$(docker image inspect --format '{{.Id}}' -- "$image")
        fi
        [[ "$image" =~ ^([a-zA-Z0-9./:_-]+@)?sha256:[0-9a-f]{64}$ ]]
        [[ "$profile" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$ ]]
        ;;
    *) echo 'Expected --sandbox IMAGE PROFILE, --invoice-example or no profile flag' >&2; exit 2 ;;
esac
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
if [[ -n "${MARIE_FIRECRACKER_CACHE:-}" && "${2:-}" == --sandbox ]]; then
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
if [[ "${2:-}" == --sandbox ]]; then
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
    cp "$src"/{sandbox_channel.py,transport.py} "$root/app/deploy/firecracker/"
    cp "$src"/../marie_sandbox/{guest.py,protocol.py,runner.py} "$root/app/deploy/marie_sandbox/"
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
    install -m 755 "$src/sandbox-init" "$root/init"
    if [[ "$profile" == sandbox-canary ]]; then
        cp "$repo/tests/integration/agent/firecracker/sandbox_canary.py" "$root/app/deploy/"
        sed -i 's/deploy.marie_sandbox.guest/deploy.sandbox_canary/' "$root/init"
        sed -i 's|model.example.org/v1/chat/completions|model.example.org|; /^secret.ref/d; /^\[agent.env\]/a OPENAI_API_KEY = "synthetic-only"' "$root/opt/workloads/default/box.toml"
        cat >> "$root/opt/workloads/default/box.toml" <<'TOML'

[[egress.model.backends]]
url = "http://127.0.0.1:8765"
TOML
        cat >> "$root/opt/workloads/wasm/box.toml" <<'TOML'

[egress.fixture]
destinations = ["api.example.org"]
[[egress.fixture.backends]]
url = "http://127.0.0.1:8765"
TOML
    fi
    chmod 755 "$root"
    chmod -R a+rX "$root/app/deploy" "$root/mnt"
else
mkdir -p "$root"/{usr/local/bin,usr/local/lib,usr/lib,etc,dev,tmp,proc,sys,mnt/work,mnt/input,opt/guest,opt/wheels}
base=python@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
docker pull --platform linux/amd64 "$base" >/dev/null
container=$(docker create --platform linux/amd64 "$base")
docker cp "$container:/usr/local/lib/python3.12" "$root/usr/local/lib/"
docker cp "$container:/usr/local/lib/libpython3.12.so.1.0" "$root/usr/local/lib/"
docker cp "$container:/usr/local/bin/python3.12" "$root/usr/local/bin/"
docker cp "$container:/usr/lib/x86_64-linux-gnu" "$root/usr/lib/"
ln -s usr/lib "$root/lib"
mkdir -p "$root/lib64"
ln -s ../usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 "$root/lib64/ld-linux-x86-64.so.2"
# The runtime loads libpython before Python can set up its own import paths.
ln -s /usr/local/lib/libpython3.12.so.1.0 "$root/usr/lib/x86_64-linux-gnu/libpython3.12.so.1.0"
uv export --project "$repo/packages/marie-agent" --frozen --no-dev --extra openai --no-emit-local --no-header > "$stage/requirements.txt"
if $example; then
    echo 'pypdf==7.2.0 --hash=sha256:5edb9b033dd55cecead9303370e6854c1a3b979669bde1c46024cde0228405b1' >> "$stage/requirements.txt"
fi
uv pip install --target "$root/opt/wheels" --python-version 3.12 --only-binary=:all: --require-hashes --link-mode copy -r "$stage/requirements.txt"
cat > "$stage/build-constraints" <<'LOCK'
hatchling==1.33.0
packaging==26.4
pathspec==1.1.1
pluggy==1.7.0
tomlkit==0.15.3
trove-classifiers==2026.9.21.13
LOCK
for package in marie-instrumentation marie-agent; do
    SOURCE_DATE_EPOCH=1704067200 uv build --build-constraints "$stage/build-constraints" --wheel "$repo/packages/$package" --out-dir "$stage/wheels"
done
for wheel in "$stage"/wheels/*.whl; do unzip -oq "$wheel" -d "$root/opt/wheels"; done
# Generated bytecode, install timestamps and randomized build paths do not belong in the image.
find "$root" -type d -name __pycache__ -prune -exec rm -rf {} +
find "$root/opt/wheels" -name uv_cache.json -delete
mkdir -p "$root/opt/wheels/deploy/firecracker"
cp "$src"/{guest.py,transport.py} "$root/opt/wheels/deploy/firecracker/"
if $example; then
    src_example="$repo/packages/marie-workflow-examples/src/marie_workflow_examples/invoice"
    guest_example="$root/opt/wheels/marie_workflow_examples/invoice"
    mkdir -p "$guest_example"
    cp "$src_example"/{guest.py,extractor.py} "$guest_example/"
    cat > "$root/opt/guest/entrypoint.py" <<'PYTHON'
from deploy.firecracker.guest import main
from marie_workflow_examples.invoice.guest import run

main(run)
PYTHON
else
    cat > "$root/opt/guest/entrypoint.py" <<'PYTHON'
from deploy.firecracker.guest import main

main()
PYTHON
fi
cp "$src/init" "$root/init"
chmod 755 "$root/init"
chmod -R a+rX "$root"
fi
mksquashfs "$root" "$out/rootfs" -noappend -all-root -no-xattrs -processors 2 -comp zstd -mkfs-time 0 -all-time 0 -no-progress >/dev/null
(cd "$out" && sha256sum kernel rootfs firecracker jailer > SHA256SUMS)

if [[ "${2:-}" == --sandbox ]]; then
    python=python3
    if [[ -x "$repo/.venv/bin/python" ]]; then python="$repo/.venv/bin/python"; fi
    (cd "$repo" && "$python" -m deploy.firecracker.profile "$out" --sandbox "$profile")
    (cd "$repo" && "$python" -m deploy.marie_sandbox.release "$out/releases/$profile.json" \
        --firecracker "$out" --opt "$root/opt")
    echo "Sandbox release ready: $out/releases/$profile.json"
fi
