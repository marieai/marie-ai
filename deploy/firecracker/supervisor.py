"""Authenticate node-local workers and pass one connected guest FD per owned attempt."""

from __future__ import annotations

import array
import json
import os
import socket
import struct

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
