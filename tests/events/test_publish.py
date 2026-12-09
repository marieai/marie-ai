import json

import pytest

from marie.events.envelope import InvalidEvent, decode_entries

SOURCE = 'https://events.example/claims'
EVENT = dict(specversion='1.0', id='run.1', source=SOURCE, type='ai.marie.ready.v1')


def entries(body, batch=False):
    return decode_entries(json.dumps(body).encode(), batch=batch)


def test_valid_optional_time_is_not_generated():
    [entry] = entries(dict(EVENT, data={'revision': 4, 'inside': None}, subject=None))
    assert entry.error is None
    assert 'time' not in entry.envelope
    assert entry.envelope['data']['inside'] is None


@pytest.mark.parametrize(
    'patch',
    [
        {'specversion': '1.0.2'},
        {'id': ''},
        {'id': None},
        {'data_base64': 'e30='},
        {'data': None},
        {'data': []},
        {'source': 'not a uri'},
        {'dataschema': 'relative/path'},
        {'time': 'yesterday'},
        {'time': '2026-12-08T10:00:00+00:72'},
        {'extension': 2**31},
        {'extension': {'x': 1}},
        {'bad_name': 1},
        {'data': {'field': '\x00'}},
        {'data': {}, 'datacontenttype': 'text/plain'},
    ],
)
def test_invalid_member_retains_batch_position(patch):
    items = entries([EVENT, dict(EVENT, **patch)], batch=True)
    assert items[0].error is None
    assert items[1].error


def test_duplicate_members_and_lossless_json():
    raw = (
        b'[{"id":"first","id":"second"},'
        + json.dumps(EVENT).encode()[:-1]
        + b',"data":{"n":1234567890.123456789}}]'
    )
    invalid, valid = decode_entries(raw, batch=True)
    assert invalid.error
    assert '1234567890.123456789' in valid.wire
    assert valid.error is None


@pytest.mark.parametrize(
    'raw', [b'[]', b'{}', b'[{},]', b'[{}]junk', b'[NaN]', b'\xff']
)
def test_invalid_batch_framing(raw):
    with pytest.raises(InvalidEvent):
        decode_entries(raw, batch=True)


def test_static_gateway_key_cannot_supply_event_scope(monkeypatch):
    from marie.auth.api_key_manager import APIKeyManager, KeyGenerator

    monkeypatch.setattr(APIKeyManager, '_keys', {})
    with pytest.raises(ValueError):
        APIKeyManager.add_key(
            dict(
                name='publisher',
                api_key=KeyGenerator.generate_key('mas_'),
                scopes=['events:publish'],
            )
        )


def test_publish_policy_requires_registered_sources():
    from marie.events.access import validate_event_policy

    with pytest.raises(ValueError, match='registered source'):
        validate_event_policy({'events:publish'}, set())


def test_grant_cli_rejects_removed_subtree_option(monkeypatch, capsys):
    import sys
    from uuid import uuid4

    from marie.events.manage_access import main

    monkeypatch.setattr(
        'marie.events.manage_access.psycopg.connect',
        lambda *_: pytest.fail('Invalid CLI arguments reached the database'),
    )
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'manage_access',
            'grant',
            '--principal-id',
            str(uuid4()),
            '--key-id',
            str(uuid4()),
            '--organization-id',
            str(uuid4()),
            '--scope',
            'events:publish',
            '--source-subtree',
            'https://issuer.test/group',
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'unrecognized arguments: --source-subtree' in capsys.readouterr().err


def test_identity_limits_use_utf8_bytes():
    source = '/' + 'a' * 2047
    event = dict(EVENT, source=source, id='é' * 256)
    assert entries(event)[0].error is None
    assert '2048' in entries(dict(event, source=source + 'a'))[0].error
    assert '512' in entries(dict(event, id=event['id'] + 'a'))[0].error
