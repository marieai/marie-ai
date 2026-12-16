"""Opt-in, single-user Firecracker supervisor for a local Studio development node."""

from __future__ import annotations

import asyncio
import fcntl
import os
import re
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from deploy.firecracker.jailer import JailedRunner, _sync_directory
from deploy.firecracker.sandbox_supervisor import SandboxSupervisor
from deploy.firecracker.service import sandbox_authority
from deploy.firecracker.supervisor import SupervisorError
from marie.executor.agent.sandbox_recovery import Lifecycle

from deploy.firecracker.local_model import LocalModel
from deploy.firecracker.profile import LOCAL_PROFILE, load_profile
from deploy.firecracker.runner import FirecrackerRunner
from deploy.firecracker.sandbox_channel import BOOT_SIZE
from marie.executor.agent.sandbox_contracts import AttemptDeployment
from marie.executor.agent.sandbox_firecracker import FirecrackerProvider


class LocalRunner(JailedRunner):
    """Share the persisted slot inventory, using a watchdog-owned VM without a host jail."""

    def _reap(self, key: str) -> None:
        # Only reached after release of the watchdog's inherited owner.lock.
        record = self.state / 'inventory' / key
        (record / 'reaped').touch(mode=0o600)
        _sync_directory(record)

    @contextmanager
    def open(
        self, key: str, slot: int, timeout: float, input_fd: int | None
    ) -> Iterator[socket.socket]:
        """Accept one read-only boot drive per signed allocation."""
        if slot != 0 or not re.fullmatch('[a-f0-9]{64}', key) or input_fd is None:
            raise SupervisorError('Invalid local attempt')
        record = self.state / 'inventory' / key
        record.mkdir(mode=0o700)
        _sync_directory(record.parent)
        try:
            with (
                (record / 'owner.lock').open('a') as owner,
                NamedTemporaryFile(dir=self.state) as drive,
            ):
                fcntl.flock(owner, fcntl.LOCK_EX)
                data = os.pread(input_fd, BOOT_SIZE + 1, 0)
                if len(data) != BOOT_SIZE:
                    raise SupervisorError('Invalid boot image')
                drive.write(data)
                drive.flush()
                runner = FirecrackerRunner(
                    self.assets / 'firecracker',
                    self.assets / 'kernel',
                    self.assets / 'rootfs',
                    self.state,
                )
                with runner.open(
                    timeout, input_image=Path(drive.name), owner_fd=owner.fileno()
                ) as vm:
                    yield vm
        finally:
            self._reap_when_unowned(key)


class LocalFirecracker(FirecrackerProvider):
    """Serve a development worker on a private user-owned Unix socket."""

    def __init__(self, config: AttemptDeployment) -> None:
        directory = Path(os.environ['MARIE_LOCAL_FIRECRACKER_DIR']).resolve(strict=True)
        uid = os.getuid()
        if (
            uid == 0
            or directory.stat().st_uid != uid
            or directory.stat().st_mode & 0o077
            or config.runtime.profile != LOCAL_PROFILE
            or len(config.bindings) != 1
            or config.bindings[0].contract != 'repository_agent'
        ):
            raise ValueError(
                'Local Firecracker requires a private development directory and repository launcher'
            )
        self.manifest = load_profile(
            directory / 'assets',
            config.runtime.profile_digest,
            os.environ['MARIE_LOCAL_FIRECRACKER_VERIFY'],
        )
        if (
            self.manifest['profile'] != LOCAL_PROFILE
            or self.manifest['rootfs_sha256'] != config.image_digest
        ):
            raise ValueError('Local Firecracker release mismatch')
        self.runner = LocalRunner(
            directory / 'assets', directory, 'local', uid, os.getgid()
        )
        self.profile = config.runtime.profile_digest
        super().__init__(
            directory / 'control.sock',
            uid,
            complete=LocalModel(
                int(os.environ['MARIE_LOCAL_MODEL_PORT']),
                os.environ['MARIE_LOCAL_MODEL_ID'],
                os.environ.get('MARIE_LOCAL_MODEL_ALIAS'),
            ),
        )

    async def serve(self, lifecycle: Lifecycle, node: str) -> None:
        """Use the worker's scheduler pool for claim verification and recovery."""
        service = SandboxSupervisor(
            os.getuid(),
            self.profile,
            1,
            sandbox_authority(lifecycle.pool, lifecycle.s),
            self.runner,
            node,
            self.manifest,
        )
        with (
            (self.endpoint.parent / 'supervisor.lock').open('a') as lock,
            socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await asyncio.to_thread(service.reconcile)
            if self.endpoint.is_socket():
                self.endpoint.unlink()
            listener.bind(str(self.endpoint))
            listener.listen(4)
            listener.setblocking(False)
            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(lifecycle.recover(node=node, provider=service))
                    budget = asyncio.Semaphore(4)

                    async def handle(conn: socket.socket) -> None:
                        try:
                            with conn:
                                conn.setblocking(True)
                                await asyncio.to_thread(service.handle, conn)
                        finally:
                            budget.release()

                    while True:
                        await budget.acquire()
                        conn, _ = await asyncio.get_running_loop().sock_accept(listener)
                        group.create_task(handle(conn))
            finally:
                self.endpoint.unlink(missing_ok=True)
