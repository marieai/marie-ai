"""Node-local privileged Firecracker supervisor. Run under a deployment-owned service manager."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
import re
import resource
import shutil
import socket
import stat
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

from marie.scheduler.agent_attempt import authorize_attempt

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
    verify: Callable[..., bool | None],
    may_seal: Callable[[str, str], bool] | None = None,
    claim: Callable[..., bool | None] | None = None,
    suspension_pool: AsyncPostgresConnectionPool | None = None,
    node: str | None = None,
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
    sandbox = manifest['capability'] == 'sandbox'
    if sandbox:
        from .sandbox_supervisor import SandboxSupervisor

        if (
            node is None
            or suspension_pool is None
            or endpoint != Path('/run/marie/sandbox.sock')
        ):
            raise ValueError(
                'Sandbox requires a dedicated supervisor, node and authority'
            )
        service = SandboxSupervisor(
            args.worker_uid,
            profile,
            args.capacity,
            sandbox_authority(
                suspension_pool,
                os.environ.get('MARIE_FIRECRACKER_SCHEMA', 'marie_scheduler'),
            ),
            runner,
            node,
            manifest,
        )
    else:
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
            capability=manifest['capability'],
        )
    with (state / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sandbox:
            service.reconcile()
        else:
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
            reconciliation = None
            if suspension_pool is not None and node is not None:
                if sandbox:
                    from marie.executor.agent.sandbox_recovery import Lifecycle

                    lifecycle = Lifecycle(
                        suspension_pool,
                        os.environ.get('MARIE_FIRECRACKER_SCHEMA', 'marie_scheduler'),
                    )
                    reconciliation = asyncio.create_task(
                        lifecycle.recover(node=node, provider=service)
                    )
                else:
                    reconciliation = asyncio.create_task(
                        _reconcile_suspensions(suspension_pool, node, runner.cleaned)
                    )
            try:
                await asyncio.to_thread(service.serve, listener)
            finally:
                if reconciliation is not None:
                    reconciliation.cancel()
                    await asyncio.gather(reconciliation, return_exceptions=True)
                endpoint.unlink(missing_ok=True)


async def reconcile_suspension_cleanup(
    pool: AsyncPostgresConnectionPool,
    *,
    node: str,
    cleaned: Callable[[str], bool],
    limit: int = 100,
) -> int:
    """Confirm suspended cleanup from this node's durable reaper receipts only."""
    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """SELECT s.id,s.job_id,s.run_attempt_id FROM marie_scheduler.job_suspension s
                JOIN marie_scheduler.job_attempt a ON a.run_attempt_id=s.run_attempt_id
                AND a.job_id=s.job_id AND a.run_owner=s.run_owner
                WHERE s.cleanup_confirmed_at IS NULL AND a.metadata#>>'{firecracker,node}'=%s
                ORDER BY COALESCE(s.cleanup_checked_at,s.created_at),s.id LIMIT %s""",
            node,
            limit,
        )
    store = SuspensionStore(pool)
    confirmed = 0
    for row in rows:
        ident, job, attempt = (
            (row[name] for name in ('id', 'job_id', 'run_attempt_id'))
            if isinstance(row, Mapping)
            else row
        )
        key = hashlib.sha256(f'{job}/{attempt}'.encode()).hexdigest()
        if await asyncio.to_thread(cleaned, key):
            try:
                await store.confirm_cleanup(str(ident), run_attempt_id=str(attempt))
            except SuspensionConflict:
                pass  # A concurrent purge or reset can invalidate the candidate.
            else:
                confirmed += 1
        async with pool.acquire() as conn:
            await conn.execute(
                'UPDATE marie_scheduler.job_suspension SET cleanup_checked_at=clock_timestamp() WHERE id=%s',
                ident,
            )
    return confirmed


async def _reconcile_suspensions(
    pool: AsyncPostgresConnectionPool,
    node: str,
    cleaned: Callable[[str], bool],
) -> None:
    while True:
        try:
            await reconcile_suspension_cleanup(pool, node=node, cleaned=cleaned)
        except Exception:
            logging.getLogger(__name__).warning(
                'Suspended cleanup reconciliation failed; retrying without admitting continuation'
            )
        await asyncio.sleep(1)


async def serve(args: argparse.Namespace) -> None:
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(os.environ['MARIE_FIRECRACKER_DSN'])
    loop = asyncio.get_running_loop()
    schema = os.environ.get('MARIE_FIRECRACKER_SCHEMA', 'marie_scheduler')

    node = os.environ['MARIE_FIRECRACKER_NODE']
    assets = Path(os.environ['MARIE_FIRECRACKER_PROFILE_DIR'])
    profile = os.environ.get('MARIE_FIRECRACKER_PROFILE')
    if profile is None:
        # The scheduled worker pins this same signed manifest in its release.
        manifest = trusted_path(assets / 'profile.json').read_bytes()
        if json.loads(manifest).get('capability') != 'sandbox':
            raise ValueError('Expected a pinned profile for legacy Firecracker workers')
        profile = hashlib.sha256(manifest).hexdigest()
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
            assets=assets,
            profile=profile,
            public_key=os.environ['MARIE_FIRECRACKER_PROFILE_PUBLIC_KEY'],
            verify=partial(authorize, claim=False),
            claim=partial(authorize, claim=True),
            suspension_pool=pool,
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
