"""Run only against the disposable database created by the M3Forge workspace test."""

import asyncio
import re
import sys
from pathlib import Path
from uuid import uuid4

import psycopg

from marie.serve.discovery.etcd_client import EtcdClient
from marie.state.semaphore_store import SemaphoreStore
from tests.integration.scheduler._gateway_suspension_ha_worker import _serve
from tests.integration.scheduler.test_gateway_suspension_ha import (
    free_port,
    install_ha_tables,
)


async def main(database: str, pg_port: str, etcd_port: str, directory: str) -> None:
    if not re.fullmatch(r'workspace_test_[0-9a-f]{32}', database):
        raise ValueError('Expected a disposable workspace test database')
    root = Path(directory)
    namespace = 'team-test-' + uuid4().hex
    async with await psycopg.AsyncConnection.connect(
        host='127.0.0.1',
        port=int(pg_port),
        dbname=database,
        user='postgres',
        autocommit=True,
    ) as conn:
        await install_ha_tables(conn)
    etcd = EtcdClient('127.0.0.1', int(etcd_port), namespace=namespace, timeout=3)
    try:
        SemaphoreStore(etcd).set_capacity('ha', 2)
        port = free_port()
        (root / 'port').write_text(str(port))
        await _serve(
            dict(
                database=dict(
                    hostname='127.0.0.1',
                    port=int(pg_port),
                    username='postgres',
                    password='',
                    database=database,
                ),
                etcd_port=int(etcd_port),
                namespace=namespace,
                name='team-test',
                artifacts=str(root / 'artifacts'),
                port=port,
                scopes=[],
                tokens=[],
                job_shape='single',
                database_auth=True,
            )
        )
    finally:
        etcd.close()


if __name__ == '__main__':
    asyncio.run(main(*sys.argv[1:]))
