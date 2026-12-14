"""Authenticate node-local workers and pass one connected guest FD per owned attempt."""

from __future__ import annotations

import array
import hashlib
import json
import os
import re
import select
import socket
import stat
import struct
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path

CONTROL_LIMIT = 4096
# Allow the watchdog wait, inventory lock wait and cgroup drain to finish in sequence.
REAP_TIMEOUT_SECONDS = 30


class SupervisorError(RuntimeError):
    """Acquisition or positive teardown confirmation failed."""


class CleanupUnconfirmed(SupervisorError):
    """The assigned slot must stay quarantined."""


def _peer_uid(sock: socket.socket) -> int:
    return struct.unpack(
        '3i', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    )[1]


def _send(sock: socket.socket, packet: dict, fd: int | None = None) -> None:
    rights = (
        []
        if fd is None
        else [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [fd]))]
    )
    sock.sendmsg([json.dumps(packet, allow_nan=False).encode()], rights)


def _receive(
    sock: socket.socket, *, limit: int = CONTROL_LIMIT
) -> tuple[dict, list[int]]:
    data, ancillary, flags, _ = sock.recvmsg(
        limit, socket.CMSG_SPACE(16), socket.MSG_CMSG_CLOEXEC
    )
    fds = []
    for level, kind, value in ancillary:
        if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
            numbers = array.array('i')
            numbers.frombytes(value[: len(value) - len(value) % numbers.itemsize])
            fds.extend(numbers)
    try:
        if not data or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(fds) > 1:
            raise SupervisorError('incomplete control message')
        message = json.loads(data)
        if not isinstance(message, dict):
            raise SupervisorError('invalid control message')
        return message, fds
    except (ValueError, RecursionError, SupervisorError):
        for fd in fds:
            os.close(fd)
        raise SupervisorError('invalid control message') from None


@dataclass(frozen=True)
class SupervisorClient:
    socket_path: Path
    job_id: str
    attempt_id: str
    profile: str
    expected_uid: int = 0
    run_owner: str | None = None
    task_digest: str | None = None

    def cleaned(self) -> bool:
        """Read the persistent local teardown receipt after a transport or worker failure."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as control:
            control.settimeout(5)
            control.connect(str(self.socket_path))
            if _peer_uid(control) != self.expected_uid:
                raise SupervisorError('unexpected supervisor identity')
            _send(
                control,
                {
                    'op': 'cleanup',
                    'job': self.job_id,
                    'attempt': self.attempt_id,
                    'profile': self.profile,
                },
            )
            reply, fds = _receive(control)
            for fd in fds:
                os.close(fd)
            if fds or set(reply) != {'cleaned'} or type(reply['cleaned']) is not bool:
                raise SupervisorError('invalid cleanup receipt')
            return reply['cleaned']

    @contextmanager
    def open(
        self, timeout: float, *, input_image: Path | None = None
    ) -> Iterator[socket.socket]:
        """Acquire a private guest channel and require the reaper's positive ACK on exit."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as control:
            control.settimeout(timeout + 5)
            control.connect(str(self.socket_path))
            if _peer_uid(control) != self.expected_uid:
                raise SupervisorError('unexpected supervisor identity')
            input_fd = (
                os.open(input_image, os.O_RDONLY | os.O_NOFOLLOW)
                if input_image
                else None
            )
            try:
                _send(
                    control,
                    {
                        'op': 'acquire',
                        'job': self.job_id,
                        'attempt': self.attempt_id,
                        'profile': self.profile,
                        'seconds': timeout,
                        **(
                            {'owner': self.run_owner, 'task_digest': self.task_digest}
                            if self.run_owner is not None
                            else {}
                        ),
                    },
                    input_fd,
                )
            finally:
                if input_fd is not None:
                    os.close(input_fd)
            reply, fds = _receive(control)
            if reply != {'op': 'acquired'} or len(fds) != 1:
                for fd in fds:
                    os.close(fd)
                raise SupervisorError('supervisor refused acquisition')
            try:
                with socket.socket(fileno=fds[0]) as connection:
                    connection.settimeout(timeout)
                    yield connection
            finally:
                control.settimeout(REAP_TIMEOUT_SECONDS + 2)
                try:
                    try:
                        _send(control, {'op': 'release'})
                    except BrokenPipeError:
                        pass  # The reaper may already have sent a positive ACK.
                    reply, fds = _receive(control)
                    for fd in fds:
                        os.close(fd)
                    if fds or reply != {'op': 'released'}:
                        raise SupervisorError('teardown unconfirmed')
                except (OSError, ValueError, SupervisorError):
                    raise SupervisorError('teardown unconfirmed') from None


class Supervisor:
    def __init__(
        self,
        worker_uid: int,
        profile: str,
        capacity: int,
        verify: Callable[..., bool | None],
        launch: Callable[
            [str, int, float, int | None], AbstractContextManager[socket.socket]
        ],
        *,
        cleaned: Callable[[str], bool] | None = None,
        seal: Callable[[str], bool] | None = None,
        may_seal: Callable[[str, str], bool] | None = None,
        claim: Callable[..., bool | None] | None = None,
        capability: str = 'text',
    ) -> None:
        if not 1 <= capacity <= 128:
            raise ValueError('invalid capacity')
        if capability not in ('text', 'invoice'):
            raise ValueError('invalid signed capability')
        self.capability = capability
        self.claim = claim
        self.worker_uid, self.profile = worker_uid, profile
        self.verify, self.launch, self.cleaned = verify, launch, cleaned
        self.lock = threading.Lock()
        self.slots = set(range(capacity))
        self.capacity = capacity
        self.seal, self.may_seal = seal, may_seal

    def handle(self, conn: socket.socket) -> None:
        fds = []
        slot = None
        try:
            conn.settimeout(2)
            if _peer_uid(conn) != self.worker_uid:
                raise SupervisorError('unexpected worker identity')
            packet, fds = _receive(conn)
            if packet.get('profile') != self.profile or any(
                not isinstance(packet.get(key), str)
                or not re.fullmatch(r'[\w.-]{1,128}', packet[key], re.ASCII)
                for key in ('job', 'attempt')
            ):
                raise SupervisorError('invalid identity')
            job, attempt = packet['job'], packet['attempt']
            key = hashlib.sha256((job + '/' + attempt).encode()).hexdigest()
            if packet.get('op') == 'cleanup':
                if (
                    set(packet) != {'op', 'job', 'attempt', 'profile'}
                    or fds
                    or self.cleaned is None
                ):
                    raise SupervisorError('invalid cleanup query')
                cleaned = self.cleaned(key)
                if (
                    not cleaned
                    and self.seal
                    and self.may_seal
                    and self.may_seal(job, attempt)
                ):
                    cleaned = self.seal(key)
                _send(conn, {'cleaned': cleaned})
                return
            fields = {'op', 'job', 'attempt', 'profile', 'seconds'}
            identity = (job, attempt)
            if self.claim is not None:
                fields.update(('owner', 'task_digest'))
                owner = packet.get('owner')
                task_digest = packet.get('task_digest')
                if (
                    not isinstance(owner, str)
                    or not 0 < len(owner.encode()) <= 256
                    or not isinstance(task_digest, str)
                    or not re.fullmatch(r'[a-f0-9]{64}', task_digest)
                ):
                    raise SupervisorError('invalid scheduled attempt')
                identity = (job, attempt, owner, task_digest)
            if (
                set(packet) != fields
                or packet['op'] != 'acquire'
                or type(packet['seconds']) not in (int, float)
                or not 0 < packet['seconds'] <= 300
            ):
                raise SupervisorError('invalid acquisition')
            if fds:
                if self.capability != 'invoice':
                    raise SupervisorError(
                        'input drive requires signed invoice capability'
                    )
                attrs = os.fstat(fds[0])
                if (
                    not stat.S_ISREG(attrs.st_mode)
                    or not 0 < attrs.st_size <= 16 * 1024 * 1024
                ):
                    raise SupervisorError('invalid input drive')
            with self.lock:
                if not self.slots:
                    raise SupervisorError('capacity exhausted')
                slot = self.slots.pop()
            if not (self.claim or self.verify)(*identity):
                raise SupervisorError('unowned or spent attempt')
            deadline = time.monotonic() + packet['seconds']
            with self.launch(
                key, slot, packet['seconds'], fds[0] if fds else None
            ) as guest:
                if self.verify(*identity):
                    _send(conn, {'op': 'acquired'}, guest.fileno())
                    last_confirmed = time.monotonic()
                    while time.monotonic() < deadline:
                        if select.select(
                            [conn], [], [], min(1, max(0, deadline - time.monotonic()))
                        )[0]:
                            conn.recv(CONTROL_LIMIT)
                            break
                        authority = self.verify(*identity)
                        if authority is True:
                            last_confirmed = time.monotonic()
                        elif (
                            authority is False or time.monotonic() - last_confirmed >= 5
                        ):
                            break
            _send(conn, {'op': 'released'})
        except CleanupUnconfirmed:
            slot = None  # Keep capacity charged until startup reconciliation proves teardown.
            try:
                _send(conn, {'op': 'quarantined'})
            except OSError:
                pass
        except Exception:
            # The response never includes a guest payload, SQL error or host path.
            try:
                _send(conn, {'op': 'refused'})
            except OSError:
                pass
        finally:
            for fd in fds:
                os.close(fd)
            if slot is not None:
                with self.lock:
                    self.slots.add(slot)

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
