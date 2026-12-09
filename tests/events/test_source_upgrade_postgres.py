"""Upgrade real 106–108 publisher identities before allowing any external delegation."""

from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

from marie.events.access import grant_parameters
from marie.events.webhook_sources import authorize_external_sources, provision_source
from marie.storage.database.postgres_pool import AsyncPostgresConnection
from tests.events.conftest import ORG, SCHEMA, TENANT
from tests.events.studio_identity import install_studio_identity, seed_studio_key


@pytest.fixture
def legacy_database():
    port = os.getenv('MARIE_EVENT_BUS_TEST_PORT')
    if not port:
        pytest.skip('Set MARIE_EVENT_BUS_TEST_PORT to a disposable local PostgreSQL')
    admin_dsn = f'host=127.0.0.1 port={int(port)} user=postgres'
    name = 'event_bus_source_upgrade_' + uuid4().hex
    dsn = admin_dsn + ' dbname=' + name
    with psycopg.connect(admin_dsn + ' dbname=postgres', autocommit=True) as admin:
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        try:
            with psycopg.connect(dsn) as conn:
                conn.execute(
                    "CREATE SCHEMA marie_scheduler; CREATE SCHEMA marie_runtime; CREATE TYPE marie_runtime.connection_visibility AS ENUM ('system','organization')"
                )
                for script in (
                    '051_sensor_enums.sql',
                    '052_sensor_tables.sql',
                    '053_event_log.sql',
                    '054_notify_sensor_event.sql',
                    '055_sensor_retention.sql',
                    '102_shared_platform_registry.sql',
                    '106_event_bus.sql',
                    '107_event_routing.sql',
                    '108_event_review_completion.sql',
                ):
                    conn.execute(
                        (SCHEMA / script)
                        .read_text()
                        .replace('{schema}', 'marie_scheduler')
                    )
                conn.execute(
                    "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Org','org',%s)",
                    (ORG, uuid4()),
                )
                conn.execute(
                    "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'Tenant','tenant')",
                    (TENANT, ORG),
                )
            yield dsn
        finally:
            admin.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'previous_external_default', [False, True], ids=['from-108', 'from-earlier-111']
)
async def test_classify_historical_owner_only_sources(
    legacy_database, monkeypatch, previous_external_default
):
    import base64

    monkeypatch.setenv(
        'MARIE_EVENT_WEBHOOK_MASTER_KEY',
        base64.urlsafe_b64encode(os.urandom(32)).decode(),
    )
    webhook = 'https://legacy.example/partner'
    workflow = 'https://legacy.example/review-required'
    external = f'urn:marie:tenant:{TENANT}:invoices'
    unknown = 'https://legacy.example/unclassified'
    adopt = 'SELECT marie_runtime.adopt_legacy_event_source($1,$2,$3,$4)'
    async with await psycopg.AsyncConnection.connect(
        legacy_database, autocommit=True
    ) as raw:
        conn = AsyncPostgresConnection(raw)
        for source in (webhook, workflow, external, unknown):
            await conn.execute(
                'SELECT * FROM marie_scheduler.event_bus_publish($1,$2,$3::jsonb)',
                ORG,
                TENANT,
                Jsonb(
                    dict(
                        specversion='1.0',
                        type='completed',
                        source=source,
                        id='historical',
                    )
                ),
            )
        # No rules exist in this fixture. A completed match pass leaves no pending entries.
        await conn.execute('DELETE FROM marie_scheduler.event_bus_pending')
        assert (
            await conn.fetchval(
                "SELECT marie_scheduler.event_bus_archive(now() + interval '1 second',100)"
            )
            == 4
        )
        if previous_external_default:
            await conn.execute(
                """ALTER TABLE marie_scheduler.event_bus_source ADD COLUMN producer_kind text NOT NULL
                                  DEFAULT 'external' CHECK(producer_kind IN ('external','workflow','webhook'))"""
            )
        for script in (
            '109_event_access.sql',
            '110_event_target_registry.sql',
            '111_event_source_registry.sql',
        ):
            await conn.execute(
                (SCHEMA / script).read_text().replace('{schema}', 'marie_scheduler')
            )
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.event_bus_source WHERE producer_kind='unclassified'"
            )
            == 4
        )

        with psycopg.connect(legacy_database) as setup:
            install_studio_identity(setup)
            _, key, _ = seed_studio_key(setup, ORG)
        for historical in (webhook, workflow, external):
            args = grant_parameters(
                ORG, TENANT, key, None, None, ['events:publish'], [historical], []
            )
            with pytest.raises(psycopg.Error) as denied:
                await conn.fetchval(
                    'SELECT marie_runtime.put_event_access_grant($1,$2,$3,$4,$5,$6,$7)',
                    *args,
                )
            assert denied.value.sqlstate in ('42501', 'P0403')
            with pytest.raises(PermissionError):
                await authorize_external_sources(conn, ORG, TENANT, [historical])
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            await provision_source(
                conn,
                'invoice',
                'workflow',
                dict(
                    source=workflow,
                    type='completed',
                    planner='invoices',
                    queue='invoices',
                    node='Review',
                    target_binding='review',
                    input_path='$.output',
                ),
                organization_id=ORG,
                tenant_id=TENANT,
            )

        other = uuid4()
        await conn.execute(
            "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES($1,$2,'Other','other')",
            other,
            ORG,
        )
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            await conn.execute(adopt, ORG, other, workflow, 'external')

        # A database client with schema usage has no adoption privilege by default.
        role = sql.Identifier('source_adopter_' + uuid4().hex)
        async with raw.transaction(force_rollback=True):
            await raw.execute(sql.SQL('CREATE ROLE {}').format(role))
            await raw.execute(
                sql.SQL('GRANT USAGE ON SCHEMA marie_runtime TO {}').format(role)
            )
            await raw.execute(sql.SQL('SET LOCAL ROLE {}').format(role))
            assert not await conn.fetchval(
                "SELECT has_function_privilege(current_user,'marie_runtime.adopt_legacy_event_source(uuid,uuid,text,text)','EXECUTE')"
            )
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with raw.transaction():
                    await conn.execute(adopt, ORG, TENANT, workflow, 'external')

        async with await psycopg.AsyncConnection.connect(
            legacy_database, autocommit=True
        ) as second_raw:
            second = AsyncPostgresConnection(second_raw)
            async with raw.transaction():
                await conn.execute(adopt, ORG, TENANT, workflow, 'workflow')
                competing = asyncio.create_task(
                    second.execute(adopt, ORG, TENANT, workflow, 'external')
                )
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(asyncio.shield(competing), 0.05)
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                await competing
        for kind, uri in [
            ('workflow', workflow),
            ('webhook', webhook),
            ('external', external),
        ]:
            await conn.execute(adopt, ORG, TENANT, uri, kind)
            await conn.execute(adopt, ORG, TENANT, uri, kind)
        await provision_source(
            conn,
            'invoice',
            'workflow',
            dict(
                source=workflow,
                type='completed',
                planner='invoices',
                queue='invoices',
                node='Review',
                target_binding='review',
                input_path='$.output',
            ),
            organization_id=ORG,
            tenant_id=TENANT,
        )
        await provision_source(
            conn,
            'partner',
            'webhook',
            dict(source=webhook, type='completed', id_path='$.id', data_path='$.data'),
            signing_secret='upgraded-provider-key',
            organization_id=ORG,
            tenant_id=TENANT,
        )
        assert await conn.fetchval(
            'SELECT marie_runtime.put_event_access_grant($1,$2,$3,$4,$5,$6,$7)',
            *grant_parameters(
                ORG, TENANT, key, None, None, ['events:publish'], [external], []
            ),
        )
        await authorize_external_sources(conn, ORG, TENANT, [external])
        for uri in (workflow, webhook, unknown):
            with pytest.raises(PermissionError):
                await authorize_external_sources(conn, ORG, TENANT, [uri])
        await conn.execute(
            (SCHEMA / '111_event_source_registry.sql')
            .read_text()
            .replace('{schema}', 'marie_scheduler')
        )
        assert dict(
            await conn.fetch(
                'SELECT source,producer_kind FROM marie_scheduler.event_bus_source'
            )
        ) == {
            workflow: 'workflow',
            webhook: 'webhook',
            external: 'external',
            unknown: 'unclassified',
        }
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.event_bus_readable WHERE archived"
            )
            == 4
        )


def test_scheduler_job_sources_preserve_legacy_reservations(legacy_database):
    legacy = 'urn:marie:job:inventory'
    canonical = f'urn:marie:job:{ORG}:{TENANT}'
    migration = (
        (SCHEMA / '115_job_event_scope.sql')
        .read_text()
        .replace('{schema}', 'marie_scheduler')
    )
    with psycopg.connect(legacy_database, autocommit=True) as conn:
        for name in (
            '002_enums.sql',
            '007_dag.sql',
            '109_event_access.sql',
            '110_event_target_registry.sql',
            '111_event_source_registry.sql',
            '113_event_scope.sql',
        ):
            conn.execute(
                (SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler')
            )
        reserve = "SELECT marie_runtime.reserve_event_source(%s,%s,%s,'external')"
        conn.execute(reserve, (ORG, TENANT, legacy))
        with pytest.raises(
            psycopg.errors.CheckViolation, match='historical event producer'
        ):
            with conn.transaction():
                conn.execute(reserve, (ORG, TENANT, canonical))
                conn.execute(migration)
        conn.execute(migration)
        conn.execute(reserve, (ORG, TENANT, legacy))
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(reserve, (ORG, TENANT, canonical))
        envelope = Jsonb(
            dict(specversion='1.0', source=canonical, id='test', type='test')
        )
        conn.execute(
            'SELECT * FROM marie_scheduler.event_bus_publish(%s,%s,%s)',
            (ORG, TENANT, envelope),
        )
        conn.execute(migration)
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                'SELECT marie_scheduler.event_bus_lock_sources(%s,%s,%s::text[],true)',
                (ORG, TENANT, [canonical]),
            )
        grant_parameters(
            None, TENANT, uuid4(), None, None, ['events:publish'], [legacy], []
        )
        with pytest.raises(ValueError, match='trusted runtime'):
            grant_parameters(
                None, TENANT, uuid4(), None, None, ['events:publish'], [canonical], []
            )
