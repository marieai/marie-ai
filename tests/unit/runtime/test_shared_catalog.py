from pathlib import Path

import psycopg
import pytest

from tests.unit.runtime.test_runtime_schema import database as database
from tests.unit.runtime.test_shared_identity_review_schema import install

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = ROOT / 'config/psql/schema'
HELM = ROOT / 'deploy/helm/charts/marie/charts/server/files/psql/schema'
CATALOG = ('139_shared_catalog.sql', '140_agent_catalog.sql')
PREPARE_CATALOG = ROOT / 'tools/runtime/prepare-execution-catalog.sql'


def test_shared_catalog_has_no_studio_dependency() -> None:
    for filename in (*CATALOG, '141_workflow_selection.sql', '143_agent_mcp_tools.sql'):
        ddl = (SCHEMA / filename).read_text()
        assert 'marie_studio' not in ddl
        assert (HELM / filename).read_text() == ddl


def test_upgrade_from_studio_views(database: psycopg.Connection) -> None:
    install(database)
    database.execute("""
        CREATE SCHEMA marie_studio;
        CREATE TABLE marie_studio.extension_installs (id uuid PRIMARY KEY);
        CREATE VIEW marie_runtime.organization_extension_tools AS
            SELECT id FROM marie_studio.extension_installs;
        CREATE VIEW marie_runtime.agent_package_access AS
            SELECT id, 'old'::varchar AS package_digest FROM marie_studio.extension_installs;
        CREATE FUNCTION marie_runtime.agent_package_tool_catalog(
            org uuid, agent_owner uuid, selected uuid[], fabric text
        ) RETURNS TABLE(tool_id uuid, name text, slug text, description text, binding text, category jsonb)
        LANGUAGE sql AS $$ SELECT NULL::uuid, NULL, NULL, NULL, NULL, NULL::jsonb $$;
    """)
    with pytest.raises(psycopg.errors.RaiseException, match='requires a table') as error:
        database.execute((SCHEMA / CATALOG[0]).read_text())
    assert 'config/psql/schema/README.md' in error.value.diag.message_hint
    assert database.execute(
        "SELECT to_regclass('marie_runtime.agent_execution')"
    ).fetchone() == (None,)

    with database.transaction():
        database.execute(PREPARE_CATALOG.read_text())
        for filename in CATALOG:
            database.execute((SCHEMA / filename).read_text())
    assert database.execute(
        "SELECT relkind FROM pg_class WHERE oid='marie_runtime.organization_extension_tools'::regclass"
    ).fetchone() == ('r',)
    assert database.execute(
        "SELECT to_regclass('marie_runtime.organization_extension_tools_package_idx') IS NOT NULL"
    ).fetchone() == (True,)


def test_upgrade_refuses_to_replace_runtime_data(database: psycopg.Connection) -> None:
    install(database)
    database.execute((SCHEMA / CATALOG[0]).read_text())
    database.execute("""
        DROP TABLE marie_runtime.organization_extension_tools;
        CREATE SCHEMA marie_studio;
        CREATE TABLE marie_studio.extension_installs (id uuid PRIMARY KEY);
        CREATE VIEW marie_runtime.organization_extension_tools AS
            SELECT id FROM marie_studio.extension_installs;
        INSERT INTO marie_runtime.agent_model_choices
            VALUES (gen_random_uuid(),'default_config','existing');
    """)
    with pytest.raises(psycopg.errors.RaiseException, match='Refusing to overwrite'):
        database.execute(PREPARE_CATALOG.read_text())
    assert database.execute(
        'SELECT model FROM marie_runtime.agent_model_choices'
    ).fetchone() == ('existing',)


def test_catalog_installs_without_studio_and_survives_replay(
    database: psycopg.Connection,
) -> None:
    install(database)
    for filename in CATALOG:
        database.execute((SCHEMA / filename).read_text())
    catalog = """SELECT binding FROM marie_runtime.agent_package_tool_catalog(
        gen_random_uuid(), gen_random_uuid(), NULL::uuid[], NULL::text
    )"""
    assert database.execute(catalog).fetchall() == []
    database.execute(
        """INSERT INTO marie_runtime.agent_tool_grants(tool_id,visibility,binding)
           VALUES (gen_random_uuid(),'system','get_node_defaults')"""
    )
    for filename in CATALOG:
        database.execute((SCHEMA / filename).read_text())
    assert database.execute(catalog).fetchall() == [('get_node_defaults',)]
    assert database.execute(
        """SELECT to_regnamespace('marie_studio'),
                  to_regclass('marie_runtime.extension_installs'),
                  to_regclass('marie_runtime.extension_providers'),
                  to_regclass('marie_runtime.agent_definitions'),
                  to_regclass('marie_runtime.workspaces')"""
    ).fetchone() == (None, None, None, None, None)
    database.execute(
        """INSERT INTO marie_runtime.agent_model_choices VALUES
           (gen_random_uuid(),'default_config','fallback'),
           (gen_random_uuid(),'feature_chat_assistant','chat')"""
    )
    assert database.execute(
        'SELECT model FROM marie_runtime.agent_model_default'
    ).fetchone() == ('chat',)
    with pytest.raises(psycopg.errors.CheckViolation):
        database.execute(
            """INSERT INTO marie_runtime.agent_model_choices
               VALUES (gen_random_uuid(),'feature_playground','private')"""
        )
