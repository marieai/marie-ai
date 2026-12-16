"""Single-attempt guest handlers shared by the isolated VM adapters."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from .agent_package import package_sources
from .protocol import WORKLOAD_NAME, invocation, output_format
from .runner import run_workload
from .workload_contract import contract_for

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
        target['contract'] != contract_for(target['workload']).binding_kind
        or target['policy'] != 'box'
        or not WORKLOAD_NAME.fullmatch(target['workload'])
        or not BINARY.is_file()
        or not os.access(BINARY, os.X_OK)
    ):
        raise ValueError('Unapproved sandbox handler')
    profile = PROFILES / target['workload'] / 'box.toml'
    if hashlib.sha256(profile.read_bytes()).hexdigest() != target['profile_digest']:
        raise ValueError('Unapproved installed application')


def invoke_handler(
    binding: dict,
    attempt_id: str,
    payload: bytes,
    *,
    package: tuple[bytes, bytes] | None = None,
    workspaces: Path | None = None,
    tool_dispatch: Callable[[bytes], bytes] | None = None,
) -> bytes:
    """Dispatch only the bound contract after bootstrap authentication."""
    check_handler(binding)
    if binding['target']['contract'] == 'plugin':
        from .plugin_handler import invoke_plugin

        return invoke_plugin(binding, attempt_id, payload)
    request = invocation(
        payload,
        max_input_bytes=binding['max_input_bytes'],
        workload=binding['target']['workload'],
        configured_output=binding['target'].get('output_format'),
    )
    files = None
    workspace = None
    if binding['target']['contract'] == 'repository_agent':
        if package is None:
            raise ValueError('Missing admitted package')
        participant = request.pop('participant', None)
        if participant is not None:
            if tool_dispatch is None:
                raise ValueError('Missing specialist channel')
            target = binding['target']
            if not participant['visit'] and any(
                participant[k] != target[k] for k in ('agent_id', 'manifest_digest')
            ):
                raise ValueError('Unexpected root agent')
            binding = {**binding, 'target': {**target, **participant}}
            if workspaces is not None:
                # Reopen only this visit's scratch files after its child returns.
                workspace = (
                    workspaces
                    / hashlib.sha256(participant['visit'].encode()).hexdigest()
                )
        files = package_sources(*package, binding, delegation=participant is not None)
    text = asyncio.run(
        run_workload(
            BINARY,
            PROFILES,
            request,
            max_output_bytes=binding['max_output_bytes'],
            **({'workspace': workspace} if workspace is not None else {}),
            **({'package_files': files} if files is not None else {}),
            **({'tool_dispatch': tool_dispatch} if tool_dispatch is not None else {}),
        )
    )
    target = binding['target']
    if target['contract'] == 'repository_agent':
        return json.dumps(
            {'text': text, 'manifest_digest': target['manifest_digest']},
            ensure_ascii=False,
        ).encode()
    if output_format(target['workload'], target.get('output_format')) == 'json':
        return text.encode()
    return json.dumps({'text': text}, ensure_ascii=False).encode()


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
        with TemporaryDirectory(prefix='marie-visits-', dir='/tmp') as workspace:
            serve_guest(conn, boot, partial(invoke_handler, workspaces=Path(workspace)))
        # PID 1 must remain alive while the VMM drains the reply.
        conn.shutdown(socket.SHUT_WR)
        conn.recv(1)


if __name__ == '__main__':
    main()
