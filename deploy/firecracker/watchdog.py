"""Independent VMM parent. EOF from the sole supervisor writer fences its child."""

from __future__ import annotations

import select
import subprocess
import sys
import time
from pathlib import Path


def watch(reader: int, deadline: float, cgroup: str, command: list[str]) -> int:
    if time.monotonic() >= deadline or select.select([reader], [], [], 0)[0]:
        return 1
    with subprocess.Popen(command, close_fds=True) as child:
        try:
            while child.poll() is None:
                remaining = deadline - time.monotonic()
                if (
                    remaining <= 0
                    or select.select([reader], [], [], min(remaining, 0.2))[0]
                ):
                    break
        finally:
            # The jailer execs Firecracker in place. PID ownership survives its UID change.
            child.kill()
            if cgroup:
                try:
                    (Path(cgroup) / 'cgroup.kill').write_text('1')
                except FileNotFoundError:
                    pass  # Launch can fail before the jailer creates its cgroup.
            child.wait()
    return 0


if __name__ == '__main__':
    sys.exit(watch(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4:]))
