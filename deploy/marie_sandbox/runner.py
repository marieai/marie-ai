"""Launch one operator-installed workload in a fresh Box Core sandbox."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import tomllib
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import MAX_TEXT_BYTES, MAX_WIRE_BYTES, WORKLOAD_NAME, decode_json
from .tool_contract import MAX_TOOL_FRAMES, valid_tool_frame


async def run_workload(
    binary: Path,
    profiles: Path,
    request: dict,
    *,
    max_output_bytes: int = MAX_TEXT_BYTES,
    package_files: dict[str, bytes] | None = None,
    workspace: Path | None = None,
    agent_python: bool = False,
    tool_dispatch: Callable[[bytes], bytes] | None = None,
) -> str:
    """Run a validated invocation with the output budget supplied by its caller."""
    if max_output_bytes <= 0:
        raise ValueError('Box workload output limit must be positive')
    name = request['workload']
    if not WORKLOAD_NAME.fullmatch(name):
        raise ValueError('Invalid Box workload')
    if agent_python and (
        name != 'python' or workspace is None or tool_dispatch is not None
    ):
        raise ValueError('Expected a private Python workspace')
    profile = profiles / name / ('agent.toml' if agent_python else 'box.toml')
    if agent_python and Path('/opt/skills').is_dir():
        profile = profiles / name / 'skills.toml'
    if not profile.is_file():
        raise ValueError('Unknown Box workload')
    with TemporaryDirectory(prefix='marie-sandbox-', dir='/tmp') as directory:
        root = Path(directory)
        workspace = workspace or root / 'workspace'
        workspace.mkdir(mode=0o700, exist_ok=True)
        if package_files is not None:
            # File names are derived from the authenticated module and a fixed allowlist.
            for filename, content in package_files.items():
                path = root / 'package' / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                path.chmod(0o444)
        # Only substitute paths from the deployment. Job data travels over stdin.
        template = profile.read_text().replace('{{run_dir}}/workspace', str(workspace))
        rendered = template.replace('{{run_dir}}', directory).replace(
            '{{profile_dir}}', json.dumps(str(profile.parent), ensure_ascii=False)[1:-1]
        )
        if agent_python and (workspace.parent / 'resources').is_dir():
            # Only the authenticated guest channel can populate this sibling.
            path = json.dumps(str(workspace.parent / 'resources'))
            rendered = rendered.replace(
                '[agent.env]', f'[agent.env]\nSKILL_RESOURCES = {path}'
            )
            rendered = rendered.replace('read = [', f'read = [{path}, ', 1)
        settings = tomllib.loads(rendered)
        if settings.get('box_dir') != str(root / 'state') or settings.get(
            'agent', {}
        ).get('workspace') != str(workspace):
            raise RuntimeError(
                'Box profile must use the invocation state and workspace'
            )
        config = root / 'box.toml'
        config.write_text(rendered)
        fields = {key: value for key, value in request.items() if key != 'workload'}
        if tool_dispatch is not None and 'session' in request:
            fields['session_output_limit'] = max_output_bytes
        payload = (
            json.dumps(
                fields,
                ensure_ascii=False,
            ).encode()
            + b'\n'
        )
        if tool_dispatch is not None and (
            package_files is None or 'tools' not in request
        ):
            raise ValueError('Unexpected tool channel')
        # Plain workloads get a private input file. Only an instrumented package
        # receives a pipe for the replies to its calls.
        input_file = root / 'input'
        input_file.write_bytes(payload)
        with input_file.open('rb') as source:
            launch = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    str(binary),
                    'run',
                    '--config',
                    str(config),
                    stdin=source if tool_dispatch is None else asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    cwd=workspace,
                    start_new_session=True,
                    limit=MAX_WIRE_BYTES if tool_dispatch else 65536,
                )
            )
            try:
                process = await asyncio.shield(launch)
                if tool_dispatch is not None:
                    return await _tool_output(
                        process, payload, tool_dispatch, max_output_bytes
                    )
                output = bytearray()
                while chunk := await process.stdout.read(16384):
                    if len(output) + len(chunk) > max_output_bytes:
                        raise ValueError(
                            f'Box workload output exceeded {max_output_bytes} bytes'
                        )
                    output.extend(chunk)
                if await process.wait() != 0:
                    raise RuntimeError('Box workload failed')
                text = output.decode('utf-8')
                if not text.strip():
                    raise ValueError('Box workload returned empty output')
                return text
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


async def _tool_output(
    process: asyncio.subprocess.Process,
    payload: bytes,
    dispatch: Callable[[bytes], bytes],
    limit: int,
) -> str:
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(payload)
    await process.stdin.drain()
    for sequence in range(MAX_TOOL_FRAMES + 1):
        line = await process.stdout.readline()
        if not line:
            raise RuntimeError('Box workload exited before producing a result')
        event = decode_json(line)
        if not isinstance(event, dict):
            raise ValueError('Invalid package tool channel event')
        if event.keys() == {'result'}:
            process.stdin.close()
            text = event['result']
            if (
                not isinstance(text, str)
                or not text.strip()
                or len(text.encode()) > limit
            ):
                raise ValueError('Invalid package result')
            if await process.stdout.read(1) or await process.wait() != 0:
                raise RuntimeError('Box workload failed')
            return text
        if (
            not valid_tool_frame(event)
            or ('checkpoint' not in event and len(line) > MAX_TEXT_BYTES)
            or sequence == MAX_TOOL_FRAMES
        ):
            raise ValueError('Invalid package tool call')
        reply = await asyncio.to_thread(dispatch, line.rstrip(b'\n'))
        process.stdin.write(reply + b'\n')
        await process.stdin.drain()
    raise ValueError('Too many package tool calls')


async def _drain_and_wait(process: asyncio.subprocess.Process) -> None:
    while await process.stdout.read(16384):
        pass
    await process.wait()
