from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from tests.unit.runtime.test_runtime_schema import database

HANDOFF = (
    Path(__file__).resolve().parents[3]
    / 'tools/runtime/shared-identity-hitl-handoff.sql'
)


def run_handoff(conn: psycopg.Connection) -> None:
    try:
        conn.execute(HANDOFF.read_text())
    except psycopg.Error:
        conn.rollback()
        raise


def test_existing_review_votes_keys_and_incoming_references_move_in_place(database):
    user, review, key = uuid4(), uuid4(), uuid4()
    database.execute(
        """
        CREATE SCHEMA marie_studio;
        CREATE SCHEMA marie_scheduler;
        CREATE TABLE marie_scheduler.hitl_request(id uuid PRIMARY KEY);
        CREATE TABLE marie_scheduler.hitl_metrics(total_requests integer);
        INSERT INTO marie_scheduler.hitl_metrics VALUES (3);
        CREATE TABLE marie_studio.hitl_metrics(total_requests integer);
        INSERT INTO marie_studio.hitl_metrics VALUES (7);
        CREATE TYPE marie_studio.hitl_request_status AS ENUM ('pending','completed');
        CREATE TABLE marie_studio."user"(id uuid PRIMARY KEY);
        CREATE TABLE marie_studio.session(id uuid PRIMARY KEY, owner uuid REFERENCES marie_studio."user");
        CREATE TABLE marie_studio.api_key(id uuid PRIMARY KEY, user_id uuid REFERENCES marie_studio."user");
        CREATE TABLE marie_studio.hitl_request(id uuid PRIMARY KEY, status marie_studio.hitl_request_status);
        CREATE TABLE marie_studio.hitl_response(id bigserial PRIMARY KEY, request_id uuid REFERENCES marie_studio.hitl_request, decision text);
        CREATE VIEW marie_studio.inbox AS SELECT r.id, v.decision FROM marie_studio.hitl_request r
            JOIN marie_studio.hitl_response v ON v.request_id=r.id;
        """
    )
    database.execute('INSERT INTO marie_studio."user" VALUES (%s)', (user,))
    database.execute('INSERT INTO marie_studio.session VALUES (%s,%s)', (uuid4(), user))
    database.execute('INSERT INTO marie_studio.api_key VALUES (%s,%s)', (key, user))
    database.execute(
        "INSERT INTO marie_studio.hitl_request VALUES (%s,'completed')", (review,)
    )
    database.execute(
        "INSERT INTO marie_studio.hitl_response(request_id, decision) VALUES (%s,'approve')",
        (review,),
    )
    objects = (
        '"user"',
        'api_key',
        'hitl_request',
        'hitl_response',
        'hitl_response_id_seq',
    )
    before = [
        database.execute(
            'SELECT to_regclass(%s)::oid', ('marie_studio.' + name,)
        ).fetchone()[0]
        for name in objects
    ]
    run_handoff(database)
    run_handoff(database)
    for name, original in zip(objects, before, strict=True):
        assert database.execute(
            'SELECT to_regclass(%s)::oid, to_regclass(%s)',
            ('marie_runtime.' + name, 'marie_studio.' + name),
        ).fetchone() == (original, None)
    assert database.execute('SELECT * FROM marie_studio.inbox').fetchone() == (
        review,
        'approve',
    )
    assert database.execute(
        'SELECT id,user_id FROM marie_runtime.api_key'
    ).fetchone() == (key, user)
    assert database.execute(
        "SELECT nextval('marie_runtime.hitl_response_id_seq')"
    ).fetchone() == (2,)
    assert database.execute(
        "SELECT to_regclass('marie_scheduler.hitl_request')"
    ).fetchone() == (None,)
    assert database.execute(
        """SELECT to_regclass('marie_runtime.hitl_metrics'),
                  (SELECT total_requests FROM marie_scheduler.hitl_metrics),
                  (SELECT total_requests FROM marie_studio.hitl_metrics)"""
    ).fetchone() == (None, 3, 7)
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        database.execute('DELETE FROM marie_runtime."user" WHERE id=%s', (user,))


def test_populated_legacy_scheduler_records_abort_the_entire_handoff(database):
    database.execute(
        """
        CREATE SCHEMA marie_scheduler;
        CREATE SCHEMA marie_studio;
        CREATE TABLE marie_studio.api_key(id uuid PRIMARY KEY);
        CREATE TABLE marie_scheduler.hitl_request(id uuid PRIMARY KEY);
        INSERT INTO marie_scheduler.hitl_request VALUES (gen_random_uuid());
        """
    )
    with pytest.raises(psycopg.Error, match='contains records'):
        run_handoff(database)
    assert database.execute(
        'SELECT count(*) FROM marie_scheduler.hitl_request'
    ).fetchone() == (1,)
    assert database.execute(
        "SELECT to_regclass('marie_studio.api_key') IS NOT NULL"
    ).fetchone() == (True,)


def test_handoff_rejects_existing_target_without_overwriting_either_table(database):
    database.execute(
        """
        CREATE SCHEMA marie_runtime;
        CREATE SCHEMA marie_studio;
        CREATE TABLE marie_runtime.api_key(id uuid PRIMARY KEY);
        CREATE TABLE marie_studio.api_key(id uuid PRIMARY KEY);
        INSERT INTO marie_runtime.api_key VALUES (gen_random_uuid());
        INSERT INTO marie_studio.api_key VALUES (gen_random_uuid());
        """
    )
    with pytest.raises(psycopg.Error, match='Both schemas own api_key'):
        run_handoff(database)
    assert database.execute(
        'SELECT (SELECT id FROM marie_runtime.api_key) <> (SELECT id FROM marie_studio.api_key)'
    ).fetchone() == (True,)
