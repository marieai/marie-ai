"""Exercise the mounted Blank Workspace claim limits from a restricted Pod."""

import errno
import os
import sys
from pathlib import Path


def check_volume(path: Path, limit: int, marker: str, resume: bool) -> None:
    stats = os.statvfs(path)
    if stats.f_blocks * stats.f_frsize != limit:
        raise RuntimeError(f"unexpected quota on {path}")
    saved = path / "marker"
    if resume:
        if saved.read_text() != marker:
            raise RuntimeError(f"wrong marker on {path}")
        print(f"{path.name} retained")
        saved.unlink()

    # A single full-size XFS reservation also needs transient metadata space.
    # Fill the last MiB with actual writes so the boundary is measured exactly.
    allocation = path / "allocation"
    with allocation.open("xb", buffering=0) as stream:
        os.posix_fallocate(stream.fileno(), 0, limit - 1048576)
        stream.seek(0, os.SEEK_END)
        for _ in range(256):
            if stream.write(bytes(4096)) != 4096:
                raise RuntimeError(f"short write on {path}")
        os.fsync(stream.fileno())
        if stream.tell() != limit or os.statvfs(path).f_bavail != 0:
            raise RuntimeError(f"wrong capacity on {path}")
        try:
            stream.write(bytes(4096))
        except OSError as error:
            if error.errno not in (errno.EDQUOT, errno.ENOSPC):
                raise
            print(
                f"{path.name} {limit} bytes accepted, next block {errno.errorcode[error.errno]}"
            )
        else:
            raise RuntimeError(f"limit exceeded on {path}")


if __name__ == "__main__":
    resume = sys.argv[1] == "resume"
    claims = [spec.split("=") for spec in sys.argv[3:]]
    for claim, size in claims:
        check_volume(
            Path("/claims") / claim, int(size), f"{sys.argv[2]}/{claim}", resume
        )

    # Keep every allocation until the whole profile fits at the same time.
    print(f"Reserved {sum(int(size) for _, size in claims)} bytes across all claims")
    for claim, _ in claims:
        path = Path("/claims") / claim
        (path / "allocation").unlink()
        if not resume:
            (path / "marker").write_text(f"{sys.argv[2]}/{claim}")
