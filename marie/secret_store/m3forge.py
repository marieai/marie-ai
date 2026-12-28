"""Shared private files used by M3Forge bootstrap and Marie services."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path


def security_dir() -> Path:
    """Locate the deployment's M3Forge credentials."""
    directory = os.environ.get('M3FORGE_SECURITY_DIR')
    if directory:
        return Path(directory)
    return (
        Path(os.environ.get('DATA_DIR') or '/mnt/data/marie-ai')
        / 'security'
        / 'm3forge'
    )


def publish_private_file(path: Path, data: bytes) -> None:
    """Publish complete bytes without replacing a concurrent writer's file."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}-') as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            pass
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def read_private_file(path: Path, limit: int) -> bytes:
    """Read a bounded, owner-only credential without following a file symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_mode & 0o077
            or info.st_uid != os.getuid()
        ):
            raise ValueError('Expected a private file owned by the service user')
        return stream.read(limit)
