"""Workspace file handling inside a single Firecracker visit."""

import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from deploy.marie_sandbox import guest
from deploy.marie_sandbox.tool_contract import ARTIFACT_LIMIT


def test_restore_and_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = AsyncMock(return_value='42\nP\n')
    monkeypatch.setattr(guest, 'run_workload', run)
    source = ('file.bin', b'\xff\x00')
    args = {'code': 'print(42)'}
    assert guest.workspace_tool(tmp_path, 'execute_python', args, source) == b'P42\n'
    assert run.await_args.kwargs['workspace'] == tmp_path
    assert run.await_args.kwargs['agent_python'] is True
    assert guest.workspace_tool(
        tmp_path, 'publish_artifact', {'name': source[0]}, None
    ) == b'F' + source[1]
    existing = tmp_path / source[0]
    existing.write_bytes(b'changes')
    assert guest.workspace_tool(tmp_path, 'execute_python', args, source).startswith(b'E')
    assert existing.read_bytes() == b'changes'
    assert list(tmp_path.iterdir()) == [existing]
    run.assert_awaited_once()


def test_reject_unpublishable_files(tmp_path: Path) -> None:
    regular = tmp_path / 'regular'
    regular.write_bytes(b'content')
    (tmp_path / 'symlink').symlink_to(regular)
    os.link(regular, tmp_path / 'alias')
    os.mkfifo(tmp_path / 'pipe')
    (tmp_path / 'empty').touch()
    with (tmp_path / 'large').open('wb') as file:
        file.truncate(ARTIFACT_LIMIT + 1)
    for name in ['../regular', 'regular', 'alias', 'symlink', 'pipe', 'empty', 'large']:
        result = guest.workspace_tool(tmp_path, 'publish_artifact', {'name': name}, None)
        assert result.startswith(b'E'), name


@pytest.mark.parametrize(
    ('failure', 'reason'),
    [(TimeoutError(), b'30 seconds'), (ValueError('Box workload output exceeded 8192 bytes'), b'8 KiB')],
)
def test_execution_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception, reason: bytes
) -> None:
    monkeypatch.setattr(guest, 'run_workload', AsyncMock(side_effect=failure))
    result = guest.workspace_tool(tmp_path, 'execute_python', {'code': 'pass'}, None)
    assert result.startswith(b'E') and reason in result
