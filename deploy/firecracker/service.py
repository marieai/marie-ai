"""Node-local privileged Firecracker supervisor. Run under a deployment-owned service manager."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import os
import re
import resource
import shutil
import socket
import stat
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


from .jailer import JailedRunner
from .profile import load_profile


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


def sandbox_authority(pool: AsyncPostgresConnectionPool, schema: str) -> Callable:
    """Check the durable allocation and its original deadline on the DB loop."""
    from psycopg import Error as DatabaseError
    from psycopg.types.json import Jsonb

    from marie.executor.agent.sandbox_allocation import SandboxStore
    from marie.executor.agent.sandbox_contracts import Claim

    if not re.fullmatch(r'[a-zA-Z_][a-zA-Z_0-9]*', schema):
        raise ValueError('Invalid scheduler schema')
    store = SandboxStore(schema)
    loop = asyncio.get_running_loop()

    async def check(claim: Claim, recovery: bool) -> float | None:
        identity = claim.claim_input
        async with pool.acquire() as tx, tx.transaction():
            if not recovery and not await store.revalidate(tx, claim):
                return None
            start = time.monotonic()
            remaining = await tx.fetchval(
                f"""SELECT EXTRACT(EPOCH FROM deadline - clock_timestamp())
                    FROM {schema}.execution_resource
                    WHERE run_attempt_id=%s AND job_id=%s AND claim=%s
                    AND claim->'handle'->>'provider'='self_hosted'
                    AND (%s OR (phase IN ('launching','ready','running') AND cleanup='pending'))""",
                identity.run_attempt_id,
                identity.job_id,
                Jsonb(claim.model_dump(mode='json')),
                recovery,
            )
            if remaining is None:
                return None
            return 1.0 if recovery else start + float(remaining)

    def authorize(claim: Claim, recovery: bool) -> float | None:
        future = asyncio.run_coroutine_threadsafe(check(claim, recovery), loop)
        try:
            return future.result(timeout=2)
        except (TimeoutError, DatabaseError):
            future.cancel()
            return None

    return authorize


async def serve_supervisor(
    args: argparse.Namespace,
    *,
    endpoint: Path,
    assets: Path,
    profile: str,
    public_key: str,
    pool: AsyncPostgresConnectionPool,
    node: str,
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
    manifest = load_profile(assets, profile, public_key)
    from .sandbox_supervisor import SandboxSupervisor

    if endpoint != Path('/run/marie/sandbox.sock'):
        raise ValueError('Sandbox requires a dedicated supervisor, node and authority')
    service = SandboxSupervisor(
        args.worker_uid,
        profile,
        args.capacity,
        sandbox_authority(
            pool,
            os.environ.get('MARIE_FIRECRACKER_SCHEMA', 'marie_scheduler'),
        ),
        runner,
        node,
        manifest,
    )
    with (state / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        service.reconcile()
        if endpoint.exists():
            if not stat.S_ISSOCK(endpoint.lstat().st_mode):
                raise ValueError('unexpected control endpoint')
            endpoint.unlink()
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(str(endpoint))
            os.chown(endpoint, 0, args.worker_gid)
            endpoint.chmod(0o660)
            listener.listen(2 * args.capacity + 2)
            from marie.executor.agent.sandbox_recovery import Lifecycle

            lifecycle = Lifecycle(
                pool,
                os.environ.get('MARIE_FIRECRACKER_SCHEMA', 'marie_scheduler'),
            )
            reconciliation = asyncio.create_task(
                lifecycle.recover(node=node, provider=service)
            )
            try:
                await asyncio.to_thread(service.serve, listener)
            finally:
                reconciliation.cancel()
                await asyncio.gather(reconciliation, return_exceptions=True)
                endpoint.unlink(missing_ok=True)


async def serve(args: argparse.Namespace) -> None:
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(os.environ['MARIE_FIRECRACKER_DSN'])
    node = os.environ['MARIE_FIRECRACKER_NODE']
    assets = Path(os.environ['MARIE_FIRECRACKER_PROFILE_DIR'])
    profile = os.environ.get('MARIE_FIRECRACKER_PROFILE')
    if profile is None:
        # The scheduled worker pins this same signed manifest in its release.
        manifest = trusted_path(assets / 'profile.json').read_bytes()
        profile = hashlib.sha256(manifest).hexdigest()
    if not node.strip() or len(node.encode()) > 256:
        raise ValueError('Invalid supervisor node ID')

    try:
        await serve_supervisor(
            args,
            endpoint=Path(os.environ['MARIE_FIRECRACKER_SUPERVISOR']),
            assets=assets,
            profile=profile,
            public_key=os.environ['MARIE_FIRECRACKER_PROFILE_PUBLIC_KEY'],
            pool=pool,
            node=node,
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
