#!/usr/bin/env bash
# Build a disposable x86_64 worker disk for the jailed DAG acceptance test.
set -euo pipefail
assets=$(realpath "${1:?usage: build-test-worker.sh ASSETS NEW_WORKER_DISK [KERNEL_RELEASE]}")
disk=$(realpath -m "${2:?missing output disk}")
release=${3:-$(uname -r)}
test ! -e "$disk" || { echo 'Output disk already exists' >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
deploy=$(realpath "$here/../../../../deploy/firecracker")
stage=$(mktemp -d -- "$(dirname "$disk")/.marie-worker.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
umask 077
root="$stage/root"
mkdir -p "$root"/{assets,bin,dev,lib64,modules,opt/deploy/firecracker,proc,runtime,state,sys,tmp}
(cd "$assets" && sha256sum --check --status SHA256SUMS)
cp "$assets"/{firecracker,jailer,kernel,rootfs} "$root/assets/"
cp "$deploy"/{jailer,runner,supervisor,transport,watchdog}.py "$root/opt/deploy/firecracker/"
cp "$here/jailed_worker.py" "$root/opt/"
busybox=$(command -v busybox)
command -v file >/dev/null || { echo 'Install file to check the BusyBox binary' >&2; exit 1; }
case "$(file -Lb "$busybox")" in
    *"statically linked"*|*"static-pie linked"*) ;;
    *) echo 'The worker needs a statically linked BusyBox' >&2; exit 1 ;;
esac
cp "$busybox" "$root/bin/"
echo "$release" > "$root/modules/release"
ln -s runtime/usr "$root/usr"
ln -s usr/lib "$root/lib"
ln -s ../usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 "$root/lib64/ld-linux-x86-64.so.2"
case "$(awk '/^vendor_id/ {print $3; exit}' /proc/cpuinfo)" in
    AuthenticAMD) module=kvm-amd ;;
    GenuineIntel) module=kvm-intel ;;
    *) echo 'An x86 KVM host is required' >&2; exit 1 ;;
esac
nested=/sys/module/${module/-/_}/parameters/nested
if [[ -r "$nested" && ! $(cat "$nested") =~ ^(Y|1)$ ]]; then
    echo 'Enable nested KVM before running the jailed worker' >&2
    exit 1
fi
modprobe --set-version "$release" --show-depends "$module" > "$stage/modules"
while read -r op path _; do
    if [[ $op == insmod ]]; then
        filename=$(basename "$path")
        case "$filename" in
            *.ko) cp "$path" "$root/modules/$filename" ;;
            *.ko.zst) filename=${filename%.zst}; zstd -dq --stdout "$path" > "$root/modules/$filename" ;;
            *.ko.xz) filename=${filename%.xz}; xz -dc "$path" > "$root/modules/$filename" ;;
            *) echo "Unsupported module format: $path" >&2; exit 1 ;;
        esac
        echo "$filename" >> "$root/modules/load-order"
    fi
done < "$stage/modules"
cp "$here/worker-init.sh" "$root/init"
chmod 755 "$root/init"
# Include writable space for a second jailed kernel/rootfs and both input copies.
bytes=$(du -sb "$root" | cut -f1)
truncate -s "$((bytes * 2 + 96 * 1024 * 1024))" "$stage/worker.ext4"
mkfs.ext4 -q -F -d "$root" "$stage/worker.ext4"
# A concurrent builder must never replace an existing image.
ln -- "$stage/worker.ext4" "$disk"
