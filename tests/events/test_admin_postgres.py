from __future__ import annotations

import base64
import json
import os
import secrets
import subprocess
import sys
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from tests.events.studio_identity import install_studio_identity, seed_studio_key


def test_operator_registration_commands(event_database, tmp_path):
    dsn, org, tenant = event_database
    with psycopg.connect(dsn) as conn:
        install_studio_identity(conn)
        _, key_id, _ = seed_studio_key(conn, org)
    db = conninfo_to_dict(dsn)
    env = dict(
        os.environ,
        PGHOST=db['host'],
        PGPORT=db['port'],
        PGDATABASE=db['dbname'],
        PGUSER=db['user'],
        MARIE_EVENT_WEBHOOK_MASTER_KEY=base64.urlsafe_b64encode(
            os.urandom(32)
        ).decode(),
    )
    source = f'urn:test:{tenant}:workflow'
    principal = str(uuid4())
    secret = secrets.token_urlsafe(32)

    def invoke(module, args, data=None, pass_fds=()):
        result = subprocess.run(
            [sys.executable, '-m', module, *args],
            input=data,
            capture_output=True,
            text=True,
            env=env,
            pass_fds=pass_fds,
            check=True,
        )
        assert secret not in result.stdout + result.stderr
        return json.loads(result.stdout) if result.stdout.strip() else None

    def admin(*args, data=None, pass_fds=()):
        return invoke(
            'marie.events.admin',
            ['--organization-id', str(org), '--tenant-id', str(tenant), *args],
            data,
            pass_fds,
        )

    def spec_file(name, spec):
        path = tmp_path / (name + '.json')
        path.write_text(json.dumps(spec))
        return str(path)

    invoke(
        'marie.events.manage_access',
        [
            'grant',
            '--key-id',
            str(key_id),
            '--principal-id',
            principal,
            '--tenant-id',
            str(tenant),
            '--scope',
            'events:emit',
            '--source',
            source,
        ],
    )
    workflow = {
        'source': source,
        'queue': 'extract',
        'planner': 'extract',
        'node': 'extract',
        'publisher_principal_id': principal,
        'type': 'test.extracted',
        'input_path': '$.output',
    }
    registration = admin(
        'source', 'put', 'extract', '-', '--kind', 'workflow', data=json.dumps(workflow)
    )
    assert registration == admin(
        'source', 'put', 'extract', '-', '--kind', 'workflow', data=json.dumps(workflow)
    )

    target = spec_file(
        'target', {'type': 'http', 'url': 'https://receiver.example/events'}
    )
    signed = admin(
        'target', 'put', 'receiver', target, '--signing-key-fd', '0', data=secret + '\n'
    )
    assert signed == admin('target', 'put', 'receiver', target)
    assert admin('target', 'disable', 'receiver')['enabled'] is False
    assert admin('target', 'list')[0]['enabled'] is False
    assert admin('target', 'enable', 'receiver')['enabled'] is True

    provider = {
        'source': f'https://events.example/{tenant}/scanner',
        'type': 'test.scan',
        'id_path': '$.id',
        'data_path': '$.document',
    }
    with (tmp_path / 'descriptor').open('w+') as key_file:
        key_file.write(secret)
        key_file.seek(0)
        fd = key_file.fileno()
        hook = admin(
            'source',
            'put',
            'scanner',
            '-',
            '--kind',
            'webhook',
            '--signing-key-fd',
            str(fd),
            data=json.dumps(provider),
            pass_fds=(fd,),
        )
    assert admin('source', 'disable', hook['id'])['enabled'] is False
    assert admin('source', 'list', '--kind', 'webhook')[0]['enabled'] is False
    assert admin('source', 'enable', hook['id'])['enabled'] is True
    assert {r['id'] for r in admin('source', 'list')} == {
        registration['id'],
        hook['id'],
    }

    with psycopg.connect(dsn) as conn:
        for table in ('event_source_registration', 'event_target_registration'):
            sql = psycopg.sql.SQL(
                'SELECT signing_ciphertext FROM marie_runtime.{} WHERE signing_ciphertext IS NOT NULL'
            ).format(psycopg.sql.Identifier(table))
            (cipher,) = conn.execute(sql).fetchone()
            assert len(cipher) > len(secret) and secret.encode() not in cipher
    ws = str(uuid4())
    for resource, config, kind in [
        ('target', {'type': 'log'}, []),
        ('source', workflow, ['--kind', 'workflow']),
    ]:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            admin(
                resource,
                'put',
                'new-workspace',
                '-',
                '--workspace-id',
                ws,
                *kind,
                data=json.dumps(config),
            )
        assert (
            failure.value.returncode == 1
            and 'existing workspace' in failure.value.stderr
        )

    org_flags = ['--organization-id', str(org)]
    shared = invoke(
        'marie.events.admin',
        [*org_flags, 'target', 'put', 'organization-audit', '-'],
        json.dumps({'type': 'log'}),
    )
    assert shared['organization_id'] == str(org) and 'tenant_id' not in shared
    external = invoke(
        'marie.events.admin',
        [*org_flags, 'source', 'put', 'shared-claims', '-', '--kind', 'external'],
        json.dumps({'source': 'https://issuer.example/organization/claims'}),
    )
    assert external['kind'] == 'external'
    invoke('marie.events.manage_access', ['revoke', '--principal-id', principal])


def test_operator_manages_fabric_subscription(event_database, monkeypatch, capsys):
    from io import StringIO

    from marie.events.platform_subscription import main

    connection = conninfo_to_dict(event_database[0])
    for field, setting in [
        ('host', 'PGHOST'),
        ('port', 'PGPORT'),
        ('user', 'PGUSER'),
        ('dbname', 'PGDATABASE'),
    ]:
        monkeypatch.setenv(setting, connection[field])

    def invoke(*args, spec=None):
        monkeypatch.setattr(
            sys, 'argv', ['platform_subscription', '--fabric', 'cli-east', *args]
        )
        if spec is not None:
            monkeypatch.setattr(sys, 'stdin', StringIO(json.dumps(spec)))
        main()
        return json.loads(capsys.readouterr().out)

    policy = {
        'pattern': {'type': ['alert']},
        'targets': [{'type': 'messaging', 'id': 'live', 'binding': 'grpc_stream'}],
    }
    saved = invoke('put', '-', '--expected-revision', '0', spec=policy)
    assert saved['revision'] == 1
    assert saved['pattern'] == {'fabricgroupid': ['cli-east'], 'type': ['alert']}
    assert invoke('get') == saved
    with pytest.raises(SystemExit) as stale:
        invoke(
            'put', '-', '--expected-revision', '0', spec={**policy, 'enabled': False}
        )
    assert stale.value.code == 1
    assert invoke('get')['enabled'] is True
