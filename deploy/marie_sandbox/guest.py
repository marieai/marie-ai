"""Single-attempt guest handlers shared by the isolated VM adapters."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import stat
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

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
        if participant is None and workspaces is not None:
            workspace = workspaces / 'agent'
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


def workspace_tool(
    workspace: Path, name: str, arguments: dict, source: tuple[str, bytes] | None
) -> bytes:
    """Use the existing offline Python workload and the agent's scratch directory."""
    from .tool_contract import ARTIFACT_LIMIT, valid_artifact_name

    try:
        if name == 'publish_artifact':
            filename = arguments['name']
            if not valid_artifact_name(filename):
                raise ValueError
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(workspace / filename, flags), 'rb') as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError
                data = handle.read(ARTIFACT_LIMIT + 1)
                if not 0 < len(data) <= ARTIFACT_LIMIT:
                    raise ValueError
                return b'F' + data
        if name != 'execute_python':
            raise ValueError
        if source:
            filename, data = source
            if not valid_artifact_name(filename):
                raise ValueError
            with NamedTemporaryFile(dir=workspace) as handle:
                handle.write(data)
                handle.flush()
                os.link(handle.name, workspace / filename)
        output = asyncio.run(
            asyncio.wait_for(
                run_workload(
                    BINARY,
                    PROFILES,
                    {'workload': 'python', 'task': arguments['code'], 'capture': True},
                    workspace=workspace,
                    agent_python=True,
                    max_output_bytes=8192,
                ),
                timeout=30,
            )
        )
        if not output.endswith(('P\n', 'E\n')):
            return b'EIncomplete Python execution.'
        return (output[-2] + output[:-2]).encode()
    except FileExistsError:
        return b'EInput filename already exists. Inspect or rename it before retrying.'
    except (asyncio.TimeoutError, TimeoutError):
        return b'EPython exceeded 30 seconds. Reduce the work and try again.'
    except ValueError as exc:
        if str(exc).startswith('Box workload output exceeded'):
            return b'EPython output exceeded 8 KiB. Print a shorter summary.'
        return b'EUse a regular nonempty file of at most 4 MiB in the workspace root.'
    except (RuntimeError, OSError, KeyError):
        return b'ECheck the filename, file size or Python runtime. No output returned.'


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
            serve_guest(
                conn,
                boot,
                partial(invoke_handler, workspaces=Path(workspace)),
                workspace=Path(workspace) / 'agent',
            )
        # PID 1 must remain alive while the VMM drains the reply.
        conn.shutdown(socket.SHUT_WR)
        conn.recv(1)


if __name__ == '__main__':
    main()
