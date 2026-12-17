from pathlib import Path

import psycopg
import pytest

from tests.unit.runtime.test_runtime_schema import database as database
from tests.unit.runtime.test_shared_identity_review_schema import install

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = ROOT / 'config/psql/schema'
HELM = ROOT / 'deploy/helm/charts/marie/charts/server/files/psql/schema'
CATALOG = ('139_shared_catalog.sql', '140_agent_catalog.sql')
WORKFLOW = '141_workflow_selection.sql'


def test_shared_catalog_has_no_studio_dependency() -> None:
    for filename in (*CATALOG, WORKFLOW):
        ddl = (SCHEMA / filename).read_text()
        assert 'marie_studio' not in ddl
        assert (HELM / filename).read_text() == ddl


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
