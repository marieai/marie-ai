"""Launch an operator-pinned jailer with per-slot identities and persisted allocation records."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .runner import running_vm, vm_config
from .supervisor import CleanupUnconfirmed, SupervisorError


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class JailedRunner:
    assets: Path
    state: Path
    cgroup_parent: str
    base_uid: int
    base_gid: int

    def __post_init__(self) -> None:
        if not re.fullmatch(
            r'[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*(?:/[a-zA-Z0-9_.-]+)*',
            self.cgroup_parent,
        ):
            raise ValueError('invalid delegated cgroup')
        if (
            '..' in Path(self.cgroup_parent).parts
            or min(self.base_uid, self.base_gid) < 1
        ):
            raise ValueError('invalid service identity')
        (self.state / 'inventory').mkdir(mode=0o700, exist_ok=True)

    def _reap(self, key: str) -> None:
        group = Path('/sys/fs/cgroup') / self.cgroup_parent / key
        jail = self.state / 'jails' / 'firecracker' / key
        try:
            if group.exists():
                (group / 'cgroup.kill').write_text('1')
                deadline = time.monotonic() + 5
                while 'populated 1' in (group / 'cgroup.events').read_text():
                    if time.monotonic() >= deadline:
                        raise TimeoutError('VMM cgroup still populated')
                    time.sleep(0.05)
                group.rmdir()
            if jail.exists():
                shutil.rmtree(jail)
            record = self.state / 'inventory' / key
            (record / 'reaped').touch(mode=0o600)
            _sync_directory(record)
        except OSError as error:
            raise CleanupUnconfirmed('VMM teardown could not be verified') from error

    def recorded(self, key: str) -> bool:
        return (self.state / 'inventory' / key).exists()

    def reconcile_sandbox(self) -> list[str]:
        """Preserve unknown inventory for explicit recovery while serving probes."""
        unknown = []
        for record in (self.state / 'inventory').iterdir():
            if not re.fullmatch(r'[a-f0-9]{64}', record.name):
                raise SupervisorError('unexpected inventory record')
            if not self.cleaned(record.name):
                try:
                    self.reap_orphan(record.name)
                except CleanupUnconfirmed:
                    unknown.append(record.name)
        return unknown

    def reap_orphan(self, key: str) -> None:
        """Only use for quarantined inventory without a local launch owner."""
        if not self.seal_unlaunched(key):
            self._reap_when_unowned(key)

    def cleaned(self, key: str) -> bool:
        return (self.state / 'inventory' / key / 'reaped').is_file()

    def seal_unlaunched(self, key: str) -> bool:
        """The cleanup outbox and launch compete on the same durable mkdir."""
        record = self.state / 'inventory' / key
        try:
            record.mkdir(mode=0o700)
        except FileExistsError:
            return self.cleaned(key)
        _sync_directory(record.parent)
        self._reap(key)
        return True

    def reconcile(self) -> None:
        """Reap unfinished allocations before accepting any new requests."""
        for record in (self.state / 'inventory').iterdir():
            if not re.fullmatch(r'[a-f0-9]{64}', record.name):
                raise SupervisorError('unexpected inventory record')
            if not (record / 'reaped').exists():
                self._reap_when_unowned(record.name)

    def _reap_when_unowned(self, key: str) -> None:
        record = self.state / 'inventory' / key
        try:
            with (record / 'owner.lock').open('a') as owner:
                deadline = time.monotonic() + 10
                while True:
                    try:
                        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise CleanupUnconfirmed('prior watchdog still owns jail')
                        time.sleep(0.05)
                self._reap(key)
        except OSError as error:
            raise CleanupUnconfirmed('cannot verify ownership of jail') from error

    @contextmanager
    def open(
        self, key: str, slot: int, timeout: float, input_fd: int | None
    ) -> Iterator[socket.socket]:
        if not re.fullmatch(r'[a-f0-9]{64}', key):
            raise ValueError('invalid jail identifier')
        deadline = time.monotonic() + timeout
        record = self.state / 'inventory' / key
        try:
            record.mkdir(mode=0o700)
        except FileExistsError as error:
            raise SupervisorError('attempt already acquired') from error
        _sync_directory(record.parent)
        try:
            base = self.state / 'jails'
            root = base / 'firecracker' / key / 'root'
            root.mkdir(mode=0o755, parents=True)
            for asset in ('kernel', 'rootfs'):
                # Copy signed content into this jail. The jailed UID never owns the image.
                shutil.copyfile(self.assets / asset, root / asset)
                (root / asset).chmod(0o444)
            if input_fd is not None:
                size = os.fstat(input_fd).st_size
                if not 0 < size <= 16 * 1024 * 1024:
                    raise ValueError('invalid input image size')
                with (root / 'input').open('xb') as dest:
                    offset = 0
                    while offset < size:
                        data = os.pread(input_fd, min(65536, size - offset), offset)
                        if not data:
                            raise ValueError('truncated input image')
                        dest.write(data)
                        offset += len(data)
                (root / 'input').chmod(0o444)
            config = vm_config(
                '/kernel', '/rootfs', '/input' if input_fd is not None else None
            )
            (root / 'config.json').write_text(json.dumps(config))
            (root / 'config.json').chmod(0o444)
            command = [
                str(self.assets / 'jailer'),
                '--id',
                key,
                '--exec-file',
                str(self.assets / 'firecracker'),
                '--uid',
                str(self.base_uid + slot),
                '--gid',
                str(self.base_gid + slot),
                '--chroot-base-dir',
                str(base),
                '--cgroup-version',
                '2',
                '--parent-cgroup',
                self.cgroup_parent,
                '--cgroup',
                'cpu.max=100000 100000',
                '--cgroup',
                'memory.max=805306368',
                '--cgroup',
                'pids.max=24',
                '--resource-limit',
                'no-file=128',
                '--resource-limit',
                'fsize=16777216',
                '--',
                '--no-api',
                '--config-file',
                '/config.json',
            ]
            group = Path('/sys/fs/cgroup') / self.cgroup_parent / key
            with (record / 'owner.lock').open('a') as owner:
                fcntl.flock(owner, fcntl.LOCK_EX)
                with running_vm(
                    command,
                    root,
                    deadline - time.monotonic(),
                    cgroup=group,
                    owner_fd=owner.fileno(),
                ) as connection:
                    yield connection
        finally:
            self._reap_when_unowned(key)
