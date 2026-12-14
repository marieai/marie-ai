"""Run inside the disposable test worker. Relay opaque bytes to its jailed guest."""

from __future__ import annotations

import os
import re
import select
import socket
from pathlib import Path

from deploy.firecracker.jailer import JailedRunner


def check_live_vmm(group: Path, jail: Path) -> None:
    (pid,) = (group / 'cgroup.procs').read_text().split()
    status = dict(
        line.split(':', 1)
        for line in Path(f'/proc/{pid}/status').read_text().splitlines()
        if ':' in line
    )
    assert Path(f'/proc/{pid}/exe').readlink().name == 'firecracker'
    assert Path(f'/proc/{pid}/root').samefile(jail / 'root')
    assert status['Uid'].split() == status['Gid'].split() == ['30000'] * 4
    assert int(status['CapEff'], 16) == 0
    assert status['NoNewPrivs'].strip() == '1'
    assert not Path(f'/proc/{pid}/ns/mnt').samefile('/proc/self/ns/mnt')
    assert status['Seccomp'].strip() == '2'
    assert (group / 'cpu.max').read_text().split() == ['100000', '100000']
    assert (group / 'memory.max').read_text().strip() == '805306368'
    assert (group / 'pids.max').read_text().strip() == '24'


def relay(port: int, release: int, guest: socket.socket) -> None:
    # Keep at most one chunk in flight per direction so release stays observable
    # even when either endpoint stops reading.
    guest.setblocking(False)
    os.set_blocking(port, False)
    to_guest = to_port = b''
    while True:
        readers = [release]
        writers = []
        if to_guest:
            writers.append(guest)
        else:
            readers.append(port)
        if to_port:
            writers.append(port)
        else:
            readers.append(guest)
        readable, writable, _ = select.select(readers, writers, [])
        if release in readable:
            return
        if port in readable:
            to_guest = os.read(port, 65536)
            if not to_guest:
                return
        if guest in readable:
            to_port = guest.recv(65536)
            if not to_port:
                return
        if port in writable:
            to_port = to_port[os.write(port, to_port) :]
        if guest in writable:
            to_guest = to_guest[guest.send(to_guest) :]


def main() -> None:
    os.umask(0o077)
    cmdline = Path('/proc/cmdline').read_text().split()
    boot = dict(arg.split('=', 1) for arg in cmdline if '=' in arg)
    key = boot['marie_attempt']
    seconds = int(boot['marie_seconds'])
    assert re.fullmatch('[a-f0-9]{64}', key) and 0 < seconds <= 300
    state = Path('/state')
    runner = JailedRunner(Path('/assets'), state, 'marie-test', 30000, 30000)
    group = Path('/sys/fs/cgroup/marie-test') / key
    jail = state / 'jails' / 'firecracker' / key
    with (
        open('/dev/vport0p1', 'r+b', buffering=0) as port,
        open('/dev/vport0p2', 'rb', buffering=0) as release,
    ):
        boot_fd = None
        if boot.get('marie_sandbox') == '1':
            boot_fd = os.memfd_create('boot', os.MFD_CLOEXEC)
            size = 65536
            while size:
                part = port.read(size)
                if not part:
                    raise EOFError('missing private boot input')
                size -= os.write(boot_fd, part)
        with runner.open(key, 0, seconds, boot_fd) as guest:
            if boot_fd is not None:
                os.close(boot_fd)
            check_live_vmm(group, jail)
            port.write(b'JAILED\n')
            try:
                relay(port.fileno(), release.fileno(), guest)
            except ConnectionError:
                pass  # Transport failure still requires positive VMM cleanup.
    assert runner.cleaned(key) and not group.exists()
    assert not jail.exists()
    print('JAILED_WORKER_REAPED', key, flush=True)


if __name__ == '__main__':
    main()
