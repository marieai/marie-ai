"""Local x86_64 KVM feasibility runner for a deployment-owned image."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


def vm_config(kernel: str, rootfs: str, input_drive: str | None) -> dict:
    drives = [
        {
            'drive_id': 'rootfs',
            'path_on_host': rootfs,
            'is_root_device': True,
            'is_read_only': True,
        }
    ]
    if input_drive is not None:
        drives.append(
            {
                'drive_id': 'input',
                'path_on_host': input_drive,
                'is_root_device': False,
                'is_read_only': True,
            }
        )
    return {
        'boot-source': {
            'kernel_image_path': kernel,
            'boot_args': 'ro root=/dev/vda rootfstype=squashfs init=/init panic=1 reboot=k quiet',
        },
        'drives': drives,
        'machine-config': {'vcpu_count': 1, 'mem_size_mib': 512},
        'vsock': {'guest_cid': 3, 'uds_path': 'vsock'},
    }


@contextmanager
def watched_process(
    command: list[str],
    directory: Path,
    deadline: float,
    *,
    cgroup: Path | None = None,
    owner_fd: int | None = None,
) -> Iterator[subprocess.Popen]:
    reader, writer = os.pipe2(os.O_CLOEXEC)
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                '-I',
                str(Path(__file__).with_name('watchdog.py').resolve()),
                str(reader),
                str(deadline),
                str(cgroup) if cgroup else '',
                *command,
            ],
            cwd=directory,
            pass_fds=(reader,) if owner_fd is None else (reader, owner_fd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={'PATH': '/usr/bin:/bin'},
            start_new_session=True,
        )
    except BaseException:
        os.close(writer)
        raise
    finally:
        os.close(reader)
    try:
        yield process
    finally:
        os.close(writer)
        process.wait(timeout=7)


@contextmanager
def running_vm(
    command: list[str],
    directory: Path,
    timeout: float,
    *,
    cgroup: Path | None = None,
    owner_fd: int | None = None,
) -> Iterator[socket.socket]:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('a positive finite timeout is required')
    deadline = time.monotonic() + timeout
    boot_deadline = min(deadline, time.monotonic() + 25)
    with watched_process(
        command, directory, deadline, cgroup=cgroup, owner_fd=owner_fd
    ) as process:
        # Linux resolves the short procfd path to the per-attempt socket even for deep jail paths.
        dirfd = os.open(directory, os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            while time.monotonic() < boot_deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f'Firecracker exited before handshake (status {process.returncode})'
                    )
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                    connection.settimeout(
                        min(0.5, max(0.01, boot_deadline - time.monotonic()))
                    )
                    try:
                        connection.connect(f'/proc/self/fd/{dirfd}/vsock')
                        connection.sendall(b'CONNECT 5000\n')
                        line = bytearray()
                        while len(line) < 32:
                            octet = connection.recv(1)
                            if not octet or octet == b'\n':
                                break
                            line.extend(octet)
                    except (FileNotFoundError, ConnectionError, TimeoutError):
                        line = b''
                    if re.fullmatch(rb'OK [0-9]+', line):
                        connection.settimeout(max(0.01, deadline - time.monotonic()))
                        yield connection
                        return
                time.sleep(0.03)
            raise TimeoutError('Firecracker guest readiness deadline elapsed')
        finally:
            os.close(dirfd)


@dataclass(frozen=True)
class FirecrackerRunner:
    binary: Path
    kernel: Path
    rootfs: Path
    work_dir: Path

    @contextmanager
    def open(
        self,
        timeout: float,
        *,
        input_image: Path | None = None,
        owner_fd: int | None = None,
    ) -> Iterator[socket.socket]:
        """Cold boot one VM and reap it on deadline, context exit or parent loss."""
        with tempfile.TemporaryDirectory(prefix='fc-', dir=self.work_dir) as directory:
            run = Path(directory)
            config = vm_config(
                str(self.kernel.resolve(strict=True)),
                str(self.rootfs.resolve(strict=True)),
                str(input_image.resolve(strict=True)) if input_image else None,
            )
            (run / 'config.json').write_text(json.dumps(config))
            command = [
                str(self.binary.resolve(strict=True)),
                '--no-api',
                '--config-file',
                'config.json',
            ]
            with running_vm(command, run, timeout, owner_fd=owner_fd) as connection:
                yield connection
