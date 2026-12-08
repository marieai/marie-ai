"""Node-local privileged Firecracker supervisor. Run under a deployment-owned service manager."""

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
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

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


async def serve_supervisor(
    args: argparse.Namespace,
    *,
    endpoint: Path,
    assets: Path,
    profile: str,
    public_key: str,
    verify: Callable[..., bool | None],
    may_seal: Callable[[str, str], bool] | None = None,
    claim: Callable[..., bool | None] | None = None,
) -> None:
    """Serve one deployment-pinned image with the caller's attempt authority."""

    if os.geteuid() != 0 or min(args.worker_uid, args.base_uid, args.base_gid) <= 0:
        raise ValueError(
            'a root service and non-root execution identities are required'
        )
    if args.base_uid <= args.worker_uid < args.base_uid + args.capacity:
        raise ValueError('worker and jailer UIDs must be disjoint')
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    state = trusted_path(args.state)
    trusted_path(endpoint.parent)
    assets = trusted_path(assets)
    for name in (
        'firecracker',
        'jailer',
        'rootfs',
        'kernel',
        'profile.json',
        'profile.sig',
    ):
        trusted_path(assets / name)
    assets = pin_profile(assets, state, profile, public_key)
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
    service = Supervisor(
        args.worker_uid,
        profile,
        args.capacity,
        verify,
        runner.open,
        cleaned=runner.cleaned,
        seal=runner.seal_unlaunched,
        may_seal=may_seal,
        claim=claim,
    )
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


async def authorize_attempt(
    pool: AsyncPostgresConnectionPool,
    schema: str,
    job: str,
    attempt: str,
    owner: str,
    *,
    task_digest: str,
    node: str,
    profile: str,
    claim: bool,
) -> bool:
    """Claim a fresh attempt once across all hosts or revalidate its existing claim."""
    if not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*', schema):
        raise ValueError('Invalid scheduler schema')
    binding = """a.job_id=j.id AND a.run_attempt_id=j.run_attempt_id AND a.run_owner=j.run_owner
        AND j.id=%s::uuid AND j.run_attempt_id=%s::uuid AND j.run_owner=%s
        AND j.state='active' AND j.run_lease_expires_at > clock_timestamp()
        AND a.terminal_at IS NULL AND a.recovery_at IS NULL AND a.executor='agent_executor'
        AND j.data->'metadata'->>'on'='agent_executor://agent/execute'
        AND encode(sha256(convert_to(j.data->'metadata'->'op_params'->>'task', 'UTF8')), 'hex')=%s"""
    if claim:
        # UPDATE rechecks the predicate on the locked attempt row when two nodes race.
        query = f"""UPDATE {schema}.job_attempt a SET metadata=jsonb_set(a.metadata, '{{firecracker}}',
                    jsonb_build_object('node', %s::text, 'profile', %s::text))
                FROM {schema}.job j WHERE {binding} AND NOT (a.metadata ? 'firecracker')
                RETURNING true"""
        return (
            await pool.fetchval(query, node, profile, job, attempt, owner, task_digest)
            is True
        )
    query = f"""SELECT EXISTS(SELECT FROM {schema}.job j, {schema}.job_attempt a
                WHERE {binding} AND a.metadata->'firecracker'->>'node'=%s
                AND a.metadata->'firecracker'->>'profile'=%s)"""
    return (
        await pool.fetchval(query, job, attempt, owner, task_digest, node, profile)
        is True
    )


async def serve(args: argparse.Namespace) -> None:
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(os.environ['MARIE_FIRECRACKER_DSN'])
    loop = asyncio.get_running_loop()
    schema = os.environ.get('MARIE_FIRECRACKER_SCHEMA', 'marie_scheduler')

    node = os.environ['MARIE_FIRECRACKER_NODE']
    profile = os.environ['MARIE_FIRECRACKER_PROFILE']
    if not node.strip() or len(node.encode()) > 256:
        raise ValueError('Invalid supervisor node ID')

    def authorize(
        job: str, attempt: str, owner: str, task_digest: str, *, claim: bool
    ) -> bool | None:
        future = asyncio.run_coroutine_threadsafe(
            authorize_attempt(
                pool,
                schema,
                job,
                attempt,
                owner,
                task_digest=task_digest,
                node=node,
                profile=profile,
                claim=claim,
            ),
            loop,
        )
        try:
            return future.result(timeout=1)
        except Exception:
            future.cancel()
            return None

    try:
        await serve_supervisor(
            args,
            endpoint=Path(os.environ['MARIE_FIRECRACKER_SUPERVISOR']),
            assets=Path(os.environ['MARIE_FIRECRACKER_PROFILE_DIR']),
            profile=profile,
            public_key=os.environ['MARIE_FIRECRACKER_PROFILE_PUBLIC_KEY'],
            verify=partial(authorize, claim=False),
            claim=partial(authorize, claim=True),
        )
    finally:
        await pool.close()


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--capacity', type=int, required=True)
    parser.add_argument('--worker-uid', type=int, required=True)
    parser.add_argument('--worker-gid', type=int, required=True)
    parser.add_argument('--base-uid', type=int, required=True)
    parser.add_argument('--base-gid', type=int, required=True)
    parser.add_argument('--cgroup-parent', required=True)
    return parser


def main() -> None:
    asyncio.run(serve(argument_parser().parse_args()))


if __name__ == '__main__':
    main()
