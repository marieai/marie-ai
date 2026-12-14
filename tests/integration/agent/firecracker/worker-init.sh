#!/bin/busybox sh
# PID 1 in the disposable test worker. All writes go to a QEMU snapshot.
set -eu
/bin/busybox --install -s /bin
export PATH=/bin
mount -t proc none /proc
mount -t sysfs none /sys
test -b /dev/vda || mount -t devtmpfs none /dev
if test "$(uname -r)" != "$(cat /modules/release)"; then
    echo 'Test worker kernel release does not match the packaged modules' >&2
    poweroff -f
fi
mount -t cgroup2 none /sys/fs/cgroup
mount -t squashfs -o ro /dev/vdb /runtime
if test -e /modules/load-order; then
    while read -r name; do insmod "/modules/$name"; done < /modules/load-order
fi
echo '+cpu +memory +pids' > /sys/fs/cgroup/cgroup.subtree_control
mkdir /sys/fs/cgroup/marie-test
echo '+cpu +memory +pids' > /sys/fs/cgroup/marie-test/cgroup.subtree_control
chown -R 0:0 /opt /assets /state
chmod 700 /state
cd /opt
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt PYTHONUNBUFFERED=1
python=/usr/local/bin/python3.12
if ! test -x "$python"; then python=/usr/bin/python3.12; fi
"$python" /opt/jailed_worker.py || echo 'JAILED_WORKER_FAILED'
poweroff -f
