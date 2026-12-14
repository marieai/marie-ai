"""Node-local, single-use allocations for scheduled sandbox workloads."""

from __future__ import annotations

import asyncio
import hashlib
import os
import select
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from marie.executor.agent.sandbox_contracts import Binding, Claim, GuestProfile
from marie.executor.agent.sandbox_provider import Allocation, Observation

from .jailer import JailedRunner
from .sandbox_channel import BOOT_SIZE, Boot
from .supervisor import (
    REAP_TIMEOUT_SECONDS,
    SupervisorError,
    _peer_uid,
    _receive,
    _send,
)


@dataclass
class _Active:
    stop: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    status: str = 'starting'


class SandboxSupervisor:
    """Use the signed sandbox profile only on a dedicated control listener."""

    def __init__(
        self,
        worker_uid: int,
        profile: str,
        capacity: int,
        authorize: Callable[[Claim, bool], float | None],
        runner: JailedRunner,
        node: str,
        manifest: dict,
    ) -> None:
        if not 1 <= capacity <= 128:
            raise ValueError('invalid capacity')
        self.worker_uid = worker_uid
        self.profile = profile
        self.capacity = capacity
        self.verify = authorize
        self.lock = threading.Lock()
        self.slots = set(range(capacity))
        self.runner = runner
        self.node = node
        self.manifest = manifest
        self.active: dict[str, _Active] = {}
        self.quarantine: dict[str, int | None] = {}

    def reconcile(self) -> None:
        """Do not reuse an unknown slot after restart, even when its reaper fails."""
        self.quarantine = dict.fromkeys(self.runner.reconcile_sandbox())

    def _status(self, key: str, dispose: bool) -> str:
        with self.lock:
            entry = self.active.get(key)
            if not dispose:
                if entry:
                    return entry.status
                if self.runner.cleaned(key):
                    return 'disposed'
                return 'unknown' if self.runner.recorded(key) else 'absent'
            if entry:
                entry.stop.set()
            elif key not in self.quarantine and self.runner.seal_unlaunched(key):
                return 'disposed' if self.runner.cleaned(key) else 'unknown'
            # A failed seal may leave an unfinished record. Retry under owner.lock.
        if entry:
            entry.done.wait(REAP_TIMEOUT_SECONDS)
        else:
            self.runner.reap_orphan(key)
            with self.lock:
                if not self.runner.cleaned(key):
                    return 'unknown'
                slot = self.quarantine.pop(key, None)
                if slot is not None:
                    self.slots.add(slot)
        return 'disposed' if self.runner.cleaned(key) else 'unknown'

    async def _observe(self, item: Allocation, dispose: bool) -> Observation:
        handle = item.claim.handle
        if handle.provider != 'self_hosted' or handle.target != self.node:
            raise ValueError('Wrong supervisor inventory')
        key = hashlib.sha256(handle.attempt_id.bytes).hexdigest()
        return Observation(await asyncio.to_thread(self._status, key, dispose))

    async def inspect(self, allocation: Allocation) -> Observation:
        """Read the host inventory after worker loss."""
        return await self._observe(allocation, False)

    async def dispose(self, allocation: Allocation) -> Observation:
        """Seal or reap the exact allocation under the recovery lease."""
        return await self._observe(allocation, True)

    def _available(self) -> bool:
        # An interrupted staging operation may have no reliable slot identity.
        return bool(self.slots) and None not in self.quarantine.values()

    def _start(self, conn: socket.socket, claim: Claim, binding: Binding) -> None:
        runtime = binding.runtime
        if (
            not isinstance(runtime, GuestProfile)
            or runtime.profile_digest != self.profile
            or runtime.profile != self.manifest['profile']
            or binding.image_digest != self.manifest['rootfs_sha256']
            or Claim.bind(claim.claim_input, binding) != claim
        ):
            raise SupervisorError('unapproved guest binding')
        key = hashlib.sha256(claim.handle.attempt_id.bytes).hexdigest()
        deadline = self.verify(claim, False)
        if not deadline or deadline <= time.monotonic():
            raise SupervisorError('unowned attempt')
        deadline = min(deadline, time.monotonic() + binding.timeout_seconds)
        boot = Boot.create(
            binding.model_dump(mode='json'), str(claim.handle.attempt_id)
        )
        with self.lock:
            if not self._available() or key in self.active or self.runner.recorded(key):
                raise SupervisorError('busy or spent')
            slot = self.slots.pop()
            self.active[key] = entry = _Active()
        try:
            with os.fdopen(os.memfd_create('boot', os.MFD_CLOEXEC), 'wb') as drive:
                drive.write(boot.drive())
                drive.flush()
                with self.runner.open(
                    key, slot, deadline - time.monotonic(), drive.fileno()
                ) as guest:
                    if (
                        entry.stop.is_set()
                        or (self.verify(claim, False) or 0) <= time.monotonic()
                        or time.monotonic() >= deadline
                    ):
                        return
                    _send(
                        conn, {'op': 'acquired', 'key': boot.key.hex()}, guest.fileno()
                    )
                    entry.status = 'live'
                    while not entry.stop.is_set() and time.monotonic() < deadline:
                        if select.select(
                            [conn], [], [], min(1, max(0, deadline - time.monotonic()))
                        )[0]:
                            break
                        if (self.verify(claim, False) or 0) <= time.monotonic():
                            break
        finally:
            with self.lock:
                if self.runner.cleaned(key):
                    self.slots.add(slot)
                else:
                    self.quarantine[key] = slot
                del self.active[key]
                entry.done.set()

    def handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(2)
            if _peer_uid(conn) != self.worker_uid:
                return
            packet, fds = _receive(conn, limit=BOOT_SIZE)
            for fd in fds:
                os.close(fd)
            if fds:
                return
            if packet == {'op': 'available'}:
                with self.lock:
                    available = self._available()
                _send(conn, {'available': available})
                return
            op = packet.get('op')
            claim = Claim.model_validate(packet.get('claim'))
            if (
                claim.handle.provider != 'self_hosted'
                or claim.handle.target != self.node
                or claim.claim_input.host_id != self.node
                or claim.claim_input.run_attempt_id != claim.handle.attempt_id
            ):
                return
            if op == 'start' and set(packet) == {'op', 'claim', 'binding'}:
                self._start(conn, claim, Binding.model_validate(packet['binding']))
            elif op in ('dispose', 'inspect') and set(packet) == {'op', 'claim'}:
                if self.verify(claim, True):
                    key = hashlib.sha256(claim.handle.attempt_id.bytes).hexdigest()
                    _send(conn, {'status': self._status(key, op == 'dispose')})
        except (OSError, ValueError, RuntimeError):
            # Closing the control connection never constitutes a positive receipt.
            return

    def serve(self, listener: socket.socket) -> None:
        """Bound unauthenticated outstanding requests before spawning handlers."""
        budget = threading.BoundedSemaphore(2 * self.capacity + 2)

        def handle(conn: socket.socket) -> None:
            try:
                with conn:
                    self.handle(conn)
            finally:
                budget.release()

        while True:
            conn, _ = listener.accept()
            if budget.acquire(blocking=False):
                threading.Thread(target=handle, args=(conn,), daemon=True).start()
            else:
                conn.close()
