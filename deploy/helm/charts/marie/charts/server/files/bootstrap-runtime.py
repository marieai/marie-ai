"""Initialize a fresh hosted Marie runtime before Studio's bootstrap hook."""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path

import psycopg

from marie.scheduler.repository.async_job_repository import (
    SCHEDULER_SCHEMA_VERSION,
    AsyncJobRepository,
)


def _verify_bundle(root: Path) -> None:
    manifest = hashlib.sha256()
    revisions = []
    # ConfigMap projects the top-level schema directory as a symlink.
    files = [*root.glob('*.sql'), *(root / 'schema').rglob('*.sql')]
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        if path.parent == root / 'schema' and path.name[:3].isdigit():
            revisions.append(int(path.name[:3]))
        digest = hashlib.sha256(path.read_bytes().rstrip(b'\n')).hexdigest()
        manifest.update(f'{relative} {digest}\n'.encode())
    if (
        manifest.hexdigest() != os.environ['M3_SQL_DIGEST']
        or max(revisions, default=0) != SCHEDULER_SCHEMA_VERSION
        or root / 'schema' != Path(os.environ['MARIE_SCHEMA_DIR'])
    ):
        raise RuntimeError('Runtime SQL bundle does not match the approved gateway')


async def _bootstrap(conn: psycopg.AsyncConnection) -> None:
    # Share the Studio session lock across the installer's individual transactions.
    await conn.execute("SET lock_timeout = '60s'")
    await conn.execute('SELECT pg_advisory_lock(1295205442, 1)')
    binding = (
        os.environ['M3_IDENTITY'],
        os.environ['M3_ENVIRONMENT'],
        os.environ['M3_OPERATION'],
        int(os.environ['M3_GENERATION']),
        os.environ['M3_FINGERPRINT'],
        os.environ['M3_SQL_DIGEST'],
    )
    async with conn.transaction():
        cursor = await conn.execute(
            "SELECT to_regclass('m3_runtime_bootstrap.receipt') IS NOT NULL"
        )
        if not (await cursor.fetchone())[0]:
            cursor = await conn.execute(
                """SELECT 1 FROM pg_namespace WHERE nspname IN
                   ('marie_scheduler','marie_runtime','marie_studio',
                    'm3_bootstrap','m3_runtime_bootstrap') LIMIT 1"""
            )
            if await cursor.fetchone():
                raise RuntimeError('Cannot adopt an existing database')
            await conn.execute(
                """CREATE SCHEMA m3_runtime_bootstrap;
                CREATE TABLE m3_runtime_bootstrap.receipt (
                    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
                    identity text NOT NULL, environment text NOT NULL,
                    operation text NOT NULL, generation bigint NOT NULL CHECK (generation > 0),
                    fingerprint text NOT NULL, sql_digest text NOT NULL,
                    phase text NOT NULL CHECK (phase IN ('initializing','complete'))
                )"""
            )
            await conn.execute(
                """INSERT INTO m3_runtime_bootstrap.receipt
                   (identity, environment, operation, generation, fingerprint, sql_digest, phase)
                   VALUES (%s,%s,%s,%s,%s,%s,'initializing')""",
                binding,
            )
        cursor = await conn.execute(
            """SELECT identity, environment, operation, generation, fingerprint,
                      sql_digest, phase FROM m3_runtime_bootstrap.receipt WHERE singleton"""
        )
        receipt = await cursor.fetchone()
        if not receipt or receipt[:-1] != binding:
            raise RuntimeError('Runtime bootstrap identity or generation mismatch')

    repository = AsyncJobRepository(
        {
            'hostname': os.environ['PGHOST'],
            'port': int(os.environ['PGPORT']),
            'username': os.environ['PGUSER'],
            'password': os.environ['PGPASSWORD'],
            'database': os.environ['PGDATABASE'],
        }
    )
    await repository.initialize()
    try:
        if not await repository.is_installed():
            if receipt[-1] != 'initializing':
                raise RuntimeError('Runtime bootstrap receipt disagrees with database')
            await repository.create_tables()
        await repository.validate_durable_scheduler_schema()
    finally:
        await repository.close()
    if receipt[-1] == 'initializing':
        await conn.execute("UPDATE m3_runtime_bootstrap.receipt SET phase = 'complete'")


async def _main() -> None:
    _verify_bundle(Path(os.environ['MARIE_PSQL_DIR']))
    async with await psycopg.AsyncConnection.connect(
        autocommit=True, connect_timeout=10
    ) as conn:
        await _bootstrap(conn)


if __name__ == '__main__':
    asyncio.run(_main())
