"""Boot a disposable, networkless KVM worker for each real jailer invocation."""

from __future__ import annotations

import math
import re
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy.firecracker.supervisor import REAP_TIMEOUT_SECONDS, CleanupUnconfirmed


@contextmanager
def open_jailed_worker(
    kernel: Path,
    disk: Path,
    rootfs: Path,
    key: str,
    timeout: float,
    logs: Path,
    *,
    sandbox_boot: bytes | None = None,
) -> Iterator[socket.socket]:
    if not re.fullmatch('[a-f0-9]{64}', key):
        raise ValueError('invalid test attempt')
    with TemporaryDirectory(prefix='marie-qemu-') as tmp, ExitStack() as stack:
        listeners = []
        ports = []
        for number, name in enumerate(('relay', 'release'), start=1):
            path = Path(tmp) / name
            listener = stack.enter_context(socket.socket(socket.AF_UNIX))
            listener.bind(str(path))
            listener.listen(1)
            listeners.append(listener)
            ports.extend(
                [
                    '-chardev',
                    f'socket,id={name},path={path}',
                    '-device',
                    f'virtserialport,nr={number},chardev={name},name=org.marie.{name}',
                ]
            )
        args = [
            'qemu-system-x86_64',
            '-machine',
            'q35,accel=kvm',
            '-cpu',
            'host',
            '-smp',
            '2',
            '-m',
            '2048',
            '-nic',
            'none',
            '-display',
            'none',
            '-monitor',
            'none',
            '-serial',
            'stdio',
            '-no-reboot',
            '-kernel',
            str(kernel),
            '-append',
            f'root=/dev/vda rw init=/init console=ttyS0 quiet panic=-1 marie_attempt={key} marie_seconds={math.ceil(timeout)}'
            + (' marie_sandbox=1' if sandbox_boot is not None else ''),
            '-device',
            'virtio-serial-pci',
            *ports,
        ]
        for source, options in (
            (disk, 'snapshot=on'),
            (rootfs, 'readonly=on'),
        ):
            args.extend(
                [
                    '-drive',
                    f'file={str(source).replace(",", ",,")},if=virtio,format=raw,{options}',
                ]
            )
        console = stack.enter_context((logs / f'jailed-{key}.log').open('x+b'))
        process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=console,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + min(25, timeout)
            connections = []
            for listener in listeners:
                listener.settimeout(max(0.001, min(10, deadline - time.monotonic())))
                connections.append(stack.enter_context(listener.accept()[0]))
            data, release = connections
            if sandbox_boot is not None:
                assert len(sandbox_boot) == 65536
                data.settimeout(timeout)
                data.sendall(sandbox_boot)
            marker = bytearray()
            while len(marker) < 7:
                data.settimeout(max(0.001, deadline - time.monotonic()))
                chunk = data.recv(7 - len(marker))
                if not chunk:
                    break
                marker.extend(chunk)
            if marker != b'JAILED\n':
                raise RuntimeError('test worker did not confirm the live jail')
            data.settimeout(timeout)
            try:
                yield data
            finally:
                try:
                    release.sendall(b'R')
                except OSError:
                    pass  # The serial log still has to confirm teardown.
                try:
                    process.wait(timeout=REAP_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired as error:
                    raise CleanupUnconfirmed('test worker did not shut down') from error
                console.seek(0)
                if (
                    process.returncode
                    or f'JAILED_WORKER_REAPED {key}'.encode()
                    not in console.read().splitlines()
                ):
                    raise CleanupUnconfirmed('test worker did not confirm teardown')
        except Exception:
            console.seek(0)
            print(f'Worker console {console.name}', flush=True)
            print(console.read()[-4096:].decode(errors='replace'), flush=True)
            raise
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
