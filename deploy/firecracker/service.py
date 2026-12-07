"""Node-local privileged invoice supervisor. Run under a deployment-owned service manager."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import os
import re
import resource
import shutil
import socket
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from .jailer import JailedRunner
from .profile import load_profile
from .supervisor import Supervisor


def trusted_path(path: Path) -> Path:
    """Require an absolute path writable only by root, including its ancestors."""
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError('operator paths must be absolute and may not contain symlinks')
    for entry in (path, *path.parents):
        attrs = entry.lstat()
        if attrs.st_uid != 0 or attrs.st_mode & 0o022:
            raise ValueError('operator paths must be owned and writable only by root')
    return path


def pin_profile(source: Path, state: Path, digest: str, public_key: str) -> Path:
    """Publish a private verified generation before any jail uses its bytes."""
    if not re.fullmatch(r'[a-f0-9]{64}', digest):
        raise ValueError('invalid profile digest')
    profiles = state / 'profiles'
    profiles.mkdir(mode=0o700, exist_ok=True)
    destination = profiles / digest
    with (profiles / 'install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            load_profile(destination, digest, public_key)
            return destination
        with TemporaryDirectory(dir=profiles) as staging:
            pending = Path(staging) / 'image'
            pending.mkdir(mode=0o700)
            for name in (
                'firecracker',
                'jailer',
                'kernel',
                'rootfs',
                'profile.json',
                'profile.sig',
            ):
                target = pending / name
                shutil.copyfile(source / name, target)
                target.chmod(0o555 if name in ('firecracker', 'jailer') else 0o444)
            load_profile(pending, digest, public_key)
            pending.rename(destination)
    return destination


async def serve(args: argparse.Namespace) -> None:
    from marie.scheduler.repository.agent_reviews import AgentReviewRepository
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

    if os.geteuid() != 0 or min(args.worker_uid, args.base_uid, args.base_gid) <= 0:
        raise ValueError(
            'a root service and non-root execution identities are required'
        )
    if args.base_uid <= args.worker_uid < args.base_uid + args.capacity:
        raise ValueError('worker and jailer UIDs must be disjoint')
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    state = trusted_path(args.state)
    endpoint = Path(os.environ['MARIE_INVOICE_SUPERVISOR'])
    trusted_path(endpoint.parent)
    assets = trusted_path(Path(os.environ['MARIE_INVOICE_PROFILE_DIR']))
    profile = os.environ['MARIE_INVOICE_PROFILE']
    node = os.environ['MARIE_INVOICE_NODE']
    for name in (
        'firecracker',
        'jailer',
        'rootfs',
        'kernel',
        'profile.json',
        'profile.sig',
    ):
        trusted_path(assets / name)
    assets = pin_profile(
        assets, state, profile, os.environ['MARIE_INVOICE_PROFILE_PUBLIC_KEY']
    )
    runner = JailedRunner(
        assets, state, args.cgroup_parent, args.base_uid, args.base_gid
    )
    parent_group = Path('/sys/fs/cgroup') / args.cgroup_parent
    if not {'cpu', 'memory', 'pids'} <= set(
        (parent_group / 'cgroup.subtree_control').read_text().split()
    ):
        raise ValueError(
            'CPU, memory and PID controllers must be enabled on the delegated cgroup'
        )
    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(os.environ['MARIE_INVOICE_DSN'])
    repo = AgentReviewRepository(
        pool,
        os.environ.get('MARIE_INVOICE_SCHEMA', 'marie_scheduler'),
        max_grant_lag_seconds=int(
            os.environ.get('MARIE_REVIEWER_MAX_GRANT_LAG_SECONDS', '300')
        ),
    )
    loop = asyncio.get_running_loop()

    def query(operation) -> bool | None:
        future = asyncio.run_coroutine_threadsafe(operation, loop)
        try:
            return future.result(timeout=1) is True
        except Exception:
            future.cancel()
            return None

    def verify(job: str, attempt: str) -> bool | None:
        return query(repo.validate_attempt(job, attempt, node, image_digest=profile))

    def may_seal(job: str, attempt: str) -> bool:
        return query(repo.cleanup_requested(job, attempt, node)) is True

    service = Supervisor(
        args.worker_uid,
        profile,
        args.capacity,
        verify,
        runner.open,
        cleaned=runner.cleaned,
        seal=runner.seal_unlaunched,
        may_seal=may_seal,
    )
    try:
        with (state / 'supervisor.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            runner.reconcile()
            if endpoint.exists():
                if not stat.S_ISSOCK(endpoint.lstat().st_mode):
                    raise ValueError('unexpected control endpoint')
                endpoint.unlink()
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
                listener.bind(str(endpoint))
                os.chown(endpoint, 0, args.worker_gid)
                endpoint.chmod(0o660)
                listener.listen(2 * args.capacity + 2)
                try:
                    await asyncio.to_thread(service.serve, listener)
                finally:
                    endpoint.unlink(missing_ok=True)
    finally:
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--capacity', type=int, required=True)
    parser.add_argument('--worker-uid', type=int, required=True)
    parser.add_argument('--worker-gid', type=int, required=True)
    parser.add_argument('--base-uid', type=int, required=True)
    parser.add_argument('--base-gid', type=int, required=True)
    parser.add_argument('--cgroup-parent', required=True)
    asyncio.run(serve(parser.parse_args()))


if __name__ == '__main__':
    main()
