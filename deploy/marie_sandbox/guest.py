"""Single-attempt guest handlers shared by the isolated VM adapters."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
from pathlib import Path

from .protocol import WORKLOAD_NAME, bounded_text, invocation
from .runner import run_workload

BINARY = Path('/opt/box/box')
PROFILES = Path('/opt/workloads')


def check_handler(binding: dict) -> None:
    """Verify the installed handler before signaling guest readiness."""
    target = binding['target']
    if target['contract'] == 'plugin':
        from .plugin_handler import check_plugin

        check_plugin(binding)
        return
    if (
        target['contract'] != 'application'
        or target['policy'] != 'box'
        or not WORKLOAD_NAME.fullmatch(target['workload'])
        or not BINARY.is_file()
        or not os.access(BINARY, os.X_OK)
    ):
        raise ValueError('Unapproved sandbox handler')
    profile = PROFILES / target['workload'] / 'box.toml'
    if hashlib.sha256(profile.read_bytes()).hexdigest() != target['profile_digest']:
        raise ValueError('Unapproved installed application')


def invoke_handler(binding: dict, attempt_id: str, payload: bytes) -> bytes:
    """Dispatch only the bound contract after bootstrap authentication."""
    check_handler(binding)
    if binding['target']['contract'] == 'plugin':
        from .plugin_handler import invoke_plugin

        return invoke_plugin(binding, attempt_id, payload)
    request = invocation(
        payload,
        max_input_bytes=binding['max_input_bytes'],
        workload=binding['target']['workload'],
    )
    text = asyncio.run(run_workload(BINARY, PROFILES, request))
    if len(text.encode()) > binding['max_output_bytes']:
        raise ValueError('Application result exceeds binding')
    if request['workload'] == 'invoice':
        return text.encode()
    return json.dumps({'text': bounded_text(text)}, ensure_ascii=False).encode()


def main() -> None:
    """Accept a single supervisor connection after guest init drops privileges."""
    from deploy.firecracker.sandbox_channel import BOOT_SIZE, Boot, serve_guest

    with os.fdopen(3, 'rb') as drive:
        boot = Boot.read(drive.read(BOOT_SIZE))
    check_handler(boot.binding)
    with socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as listener:
        listener.bind((socket.VMADDR_CID_ANY, 5000))
        listener.listen(1)
        conn, _ = listener.accept()
    with conn:
        conn.settimeout(boot.binding['timeout_seconds'])
        serve_guest(conn, boot, invoke_handler)
        # PID 1 must remain alive while the VMM drains the reply.
        conn.shutdown(socket.SHUT_WR)
        conn.recv(1)


if __name__ == '__main__':
    main()
