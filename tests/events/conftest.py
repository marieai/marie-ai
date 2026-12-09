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


@pytest.fixture(scope='module')
def event_database(request: pytest.FixtureRequest) -> Iterator[tuple[str, UUID]]:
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
                for name in (
                    '046_hitl_tables.sql',
                    '051_sensor_enums.sql',
                    '052_sensor_tables.sql',
                    '053_event_log.sql',
                    '054_notify_sensor_event.sql',
                    '055_sensor_retention.sql',
                    '093_runtime_registry.sql',
                    '102_shared_platform_registry.sql',
                    '102_shared_runtime_identity.sql',
                    '106_event_bus.sql',
                    '107_event_routing.sql',
                    '108_event_review_completion.sql',
                    '109_event_access.sql',
                    '110_event_target_registry.sql',
                    '111_event_source_registry.sql',
                    '113_event_scope.sql',
                    '114_messaging_event_targets.sql',
                    '116_native_review_completion.sql',
                    '123_shared_review_trigger.sql',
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
            yield dsn, ORG
        finally:
            admin.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
