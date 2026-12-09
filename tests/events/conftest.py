from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import sql

SCHEMA = Path(__file__).resolve().parents[2] / 'config/psql/schema'
ORG = UUID('cadbfe90-7ab9-4aff-9c7e-f00d10020001')
TENANT = UUID('cadbfe90-7ab9-4aff-9c7e-f00d10020002')


@pytest.fixture(scope='module')
def event_database(request: pytest.FixtureRequest) -> Iterator[tuple[str, UUID, UUID]]:
    port = os.getenv('MARIE_EVENT_BUS_TEST_PORT')
    if not port:
        pytest.skip('Set MARIE_EVENT_BUS_TEST_PORT to a disposable local PostgreSQL')
    admin_dsn = f'host=127.0.0.1 port={int(port)} user=postgres dbname=postgres'
    db = 'event_bus_test_' + uuid4().hex
    dsn = f'host=127.0.0.1 port={int(port)} user=postgres dbname={db}'
    with psycopg.connect(admin_dsn, autocommit=True) as admin:
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(db)))
        try:
            with psycopg.connect(dsn) as conn:
                conn.execute(
                    'CREATE SCHEMA marie_scheduler; CREATE SCHEMA marie_runtime'
                )
                conn.execute(
                    "CREATE TYPE marie_runtime.connection_visibility AS ENUM ('system','organization')"
                )
                for name in (
                    '051_sensor_enums.sql',
                    '052_sensor_tables.sql',
                    '053_event_log.sql',
                    '054_notify_sensor_event.sql',
                    '055_sensor_retention.sql',
                    '102_shared_platform_registry.sql',
                    '106_event_bus.sql',
                    '107_event_routing.sql',
                    '109_event_access.sql',
                    '110_event_target_registry.sql',
                    '111_event_source_registry.sql',
                    '113_event_scope.sql',
                    '114_messaging_event_targets.sql',
                    '117_event_worker_fence.sql',
                    '122_organization_event_routing.sql',
                ):
                    if hasattr(request, 'param') and int(name[:3]) > request.param:
                        continue
                    conn.execute(
                        (SCHEMA / name)
                        .read_text()
                        .replace('{schema}', 'marie_scheduler')
                    )
                conn.execute(
                    "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Org','test',%s)",
                    (ORG, uuid4()),
                )
                conn.execute(
                    "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'Tenant','test')",
                    (TENANT, ORG),
                )
            yield dsn, ORG, TENANT
        finally:
            admin.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
