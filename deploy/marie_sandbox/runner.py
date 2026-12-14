"""Launch one operator-installed workload in a fresh Box Core sandbox."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import tomllib
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import INVOICE_OUTPUT_BYTES, MAX_TEXT_BYTES, WORKLOAD_NAME, bounded_text


async def run_workload(binary: Path, profiles: Path, request: dict) -> str:
    name = request['workload']
    if not WORKLOAD_NAME.fullmatch(name):
        raise ValueError('Invalid Box workload')
    profile = profiles / name / 'box.toml'
    if not profile.is_file():
        raise ValueError('Unknown Box workload')
    with TemporaryDirectory(prefix='marie-sandbox-', dir='/tmp') as directory:
        root = Path(directory)
        workspace = root / 'workspace'
        workspace.mkdir(mode=0o700)
        # Only substitute paths from the deployment. Job data travels over stdin.
        template = profile.read_text()
        rendered = template.replace('{{run_dir}}', directory).replace(
            '{{profile_dir}}', json.dumps(str(profile.parent), ensure_ascii=False)[1:-1]
        )
        settings = tomllib.loads(rendered)
        if settings.get('box_dir') != str(root / 'state') or settings.get(
            'agent', {}
        ).get('workspace') != str(workspace):
            raise RuntimeError(
                'Box profile must use the invocation state and workspace'
            )
        config = root / 'box.toml'
        config.write_text(rendered)
        payload = (
            json.dumps(
                {
                    k: request[k]
                    for k in ('task', 'system_message', 'session', 'model', 'invoice')
                    if k in request
                },
                ensure_ascii=False,
            ).encode()
            + b'\n'
        )
        # Feed stdin from a private file so a workload that never reads it cannot
        # deadlock the output limit. The descriptor is the only guest access needed.
        input_file = root / 'input'
        input_file.write_bytes(payload)
        with input_file.open('rb') as source:
            launch = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    str(binary),
                    'run',
                    '--config',
                    str(config),
                    stdin=source,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    cwd=workspace,
                    start_new_session=True,
                )
            )
            try:
                process = await asyncio.shield(launch)
                output = bytearray()
                while chunk := await process.stdout.read(16384):
                    output.extend(chunk)
                    if len(output) > (
                        INVOICE_OUTPUT_BYTES if name == 'invoice' else MAX_TEXT_BYTES
                    ):
                        raise ValueError('Box workload output exceeded 64 KiB')
                if await process.wait() != 0:
                    raise RuntimeError('Box workload failed')
                text = output.decode('utf-8')
                return text if name == 'invoice' else bounded_text(text)
            finally:
                process = await launch
                if process.returncode is None:
                    # Let Box stop its own workload process group and namespace reaper.
                    with suppress(ProcessLookupError):
                        process.terminate()
                    try:
                        async with asyncio.timeout(3):
                            await _drain_and_wait(process)
                    except TimeoutError:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        await _drain_and_wait(process)


async def _drain_and_wait(process: asyncio.subprocess.Process) -> None:
    while await process.stdout.read(16384):
        pass
    await process.wait()
