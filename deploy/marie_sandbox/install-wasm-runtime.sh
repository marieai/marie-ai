#!/bin/sh
# Install the Python bindings and the matching patched Wasmtime C API.
set -eu
python_bin=$1
package_dir=$2
arch=$(uname -m)
case "$arch" in
    x86_64) digest=a568e7d5e9beb8cd46960dd704409c7ca25d66933549601d3a4351daf4c64ede ;;
    aarch64) digest=5473bceff8baa3e8dea1ee9f2ff293caf46d0e6eaef2ded999bd3479d9c90bef ;;
    *) echo "Unsupported Wasmtime architecture" >&2; exit 1 ;;
esac
release="wasmtime-v51.0.1-$arch-linux-c-api"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
archive=${3:-$stage/runtime.tar.xz}
if [ "$#" -lt 3 ]; then
    curl -fsSL --connect-timeout 10 --max-time 120 --speed-limit 1024 --speed-time 30 --retry 3 \
        "https://github.com/bytecodealliance/wasmtime/releases/download/v51.0.1/$release.tar.xz" -o "$archive"
fi
echo "$digest  $archive" | sha256sum -c -
tar -xJOf "$archive" "$release/lib/libwasmtime.so" > "$stage/runtime.so"
"$python_bin" -m pip install --no-cache-dir 'wasmtime==51.0.0' "$package_dir"
site_packages=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
install -m 0644 "$stage/runtime.so" "$site_packages/wasmtime/linux-$arch/_libwasmtime.so"
"$python_bin" -c 'from wasmtime.component import Component'
