import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.excepts import BadConfigSource


@pytest.fixture(autouse=True)
def empty_key_registry(monkeypatch):
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    monkeypatch.setattr(APIKeyManager, '_database', None)


@pytest.fixture
def auth_setup():
    from marie.utils.server_runtime import setup_auth

    return setup_auth


def credential(*, enabled=True):
    return {
        'name': 'startup-test',
        'api_key': KeyGenerator.generate_key('mas_'),
        'enabled': enabled,
    }


@pytest.mark.parametrize('config', [None, {}, {'keys': []}])
def test_missing_credentials_refuse_startup(auth_setup, config):
    with pytest.raises(BadConfigSource, match='auth_boot_no_enabled_keys'):
        auth_setup(config)
    assert APIKeyManager.get_keys() == {}


@pytest.mark.parametrize('enabled', [False, 'false', '0', 'no'])
def test_disabled_credentials_cannot_satisfy_startup(auth_setup, enabled):
    with pytest.raises(BadConfigSource, match='auth_boot_no_enabled_keys'):
        auth_setup({'keys': [credential(enabled=enabled)]})
    assert APIKeyManager.get_keys() == {}


@pytest.mark.parametrize('prefix', ['mas_', 'mau_'])
def test_generated_credentials_load_with_existing_policy(auth_setup, prefix):
    key = credential()
    key.update(
        api_key=KeyGenerator.generate_key(prefix),
        scopes=['runtime-observability'],
        allowed_fabrics=['fabric-a'],
    )
    auth_setup({'keys': [key]})
    assert APIKeyManager.is_valid(key['api_key'])
    assert APIKeyManager.can_observe_runtime(key['api_key'], 'fabric-a')
    assert not APIKeyManager.can_observe_runtime(key['api_key'], 'fabric-b')


@pytest.mark.parametrize(
    'value', ['', ' ', '${{ ENV.UNSET_KEY }}', None, 123, 'mas_' + '!' * 54]
)
def test_malformed_credential_error_is_redacted(auth_setup, value):
    key = credential()
    key['api_key'] = value
    with pytest.raises(BadConfigSource, match='auth_boot_invalid_key') as caught:
        auth_setup({'keys': [key]})
    if isinstance(value, str) and value.strip():
        assert value not in str(caught.value)
    assert APIKeyManager.get_keys() == {}


def test_published_example_credentials_refuse_startup(auth_setup):
    examples = re.findall(
        r'(?:mas|mau)_[A-Za-z0-9_-]{54}', APIKeyManager.from_config.__doc__
    )
    assert len(examples) == 5
    legacy_gateway_docs = (
        Path(__file__).resolve().parents[2] / 'poc/custom_gateway/README.md'
    )
    legacy_keys = set(
        re.findall(r'mau_[A-Za-z0-9_-]{54}', legacy_gateway_docs.read_text())
    )
    assert len(legacy_keys) == 1
    for example in [*examples, *legacy_keys]:
        with pytest.raises(BadConfigSource, match='auth_boot_example_key') as caught:
            auth_setup({'keys': [{'name': 'published-example', 'api_key': example}]})
        assert example not in str(caught.value)
    assert APIKeyManager.get_keys() == {}


@pytest.mark.parametrize(
    'relative_path',
    [
        'config/service/marie-gateway-4.0.0.yml',
        'config/service/extract/marie-extract-4.0.0.yml',
        'deploy/helm/charts/marie/charts/server/files/service/marie-gateway-4.0.0.yml',
        'deploy/helm/charts/marie/charts/executor/files/service/extract/marie-extract-4.0.0.yml',
    ],
)
def test_shipped_config_loads_provisioned_credentials(
    auth_setup, monkeypatch, relative_path
):
    from marie.jaml import JAML

    service_key = KeyGenerator.generate_key('mas_')
    user_key = KeyGenerator.generate_key('mau_')
    monkeypatch.setenv('MARIE_GATEWAY_API_KEY', service_key)
    monkeypatch.setenv('MARIE_GATEWAY_USER_API_KEY', user_key)
    with (Path(__file__).resolve().parents[2] / relative_path).open() as source:
        config = JAML.load_no_tags(source, substitute=True)
    auth = config.get('auth') or config['with']['auth']
    if relative_path.endswith('/marie-gateway-4.0.0.yml'):
        assert auth == {'provider': 'database'}
        return
    auth_setup(auth)
    assert APIKeyManager.is_valid(service_key)
    assert APIKeyManager.is_valid(user_key)


def test_helm_mock_executor_loads_provisioned_service_key(auth_setup, monkeypatch):
    from marie.conf.helper import load_yaml

    key = KeyGenerator.generate_key('mas_')
    monkeypatch.setenv('MARIE_GATEWAY_API_KEY', key)
    path = (
        Path(__file__).resolve().parents[2]
        / 'deploy/helm/charts/marie/charts/executor/files/service/mock/marie-mock-sandbox.yml'
    )
    auth_setup(load_yaml(str(path)).get('auth'))
    assert APIKeyManager.is_valid(key)


@pytest.mark.parametrize(
    'config',
    [[], 'invalid', {'keys': {}}, {'keys': [None]}, {'keys': [{'api_key': 'x'}]}],
)
def test_invalid_config_shape_has_a_safe_startup_error(auth_setup, config):
    with pytest.raises(BadConfigSource, match='auth_boot_invalid_configuration'):
        auth_setup(config)


def test_later_invalid_key_never_partially_loads_registry(auth_setup):
    first = credential()
    invalid = credential()
    invalid['api_key'] = 'private-startup-test-marker'
    with pytest.raises(BadConfigSource):
        auth_setup({'keys': [first, invalid]})
    assert not APIKeyManager.is_valid(first['api_key'])


class ListenerSetupReached(Exception):
    pass


def gateway_without_resources(config):
    from marie.serve.runtimes.gateway.marie import MarieServerGateway

    gateway = object.__new__(MarieServerGateway)
    gateway.args = {'auth': config}
    gateway.runtime_args = SimpleNamespace(host='0.0.0.0')
    gateway.logger = SimpleNamespace(debug=lambda *args: None)
    return gateway


@pytest.mark.asyncio
async def test_gateway_rejects_missing_auth_before_listener_setup(monkeypatch):
    from marie.serve.runtimes.servers.composite import CompositeServer

    opened = []

    async def listener_setup(self):
        opened.append(True)
        raise ListenerSetupReached

    monkeypatch.setattr(CompositeServer, 'setup_server', listener_setup)
    gateway = gateway_without_resources({})
    with pytest.raises(BadConfigSource, match='auth.provider'):
        await gateway.setup_server()
    assert opened == []


@pytest.mark.asyncio
async def test_gateway_selects_database_before_listener_setup(monkeypatch):
    from marie.serve.runtimes.servers.composite import CompositeServer

    repository = object()
    monkeypatch.setattr(APIKeyManager, '_database', None)
    monkeypatch.setattr(APIKeyManager, '_keys', {})

    async def listener_setup(self):
        assert APIKeyManager._database is repository
        assert not APIKeyManager.get_keys()
        raise ListenerSetupReached

    monkeypatch.setattr(CompositeServer, 'setup_server', listener_setup)
    gateway = gateway_without_resources(
        {'provider': 'database', 'keys': [credential()]}
    )
    with pytest.raises(BadConfigSource, match='remove auth.keys'):
        await gateway.setup_server()
    gateway.args = {'auth': {'provider': 'database'}}
    gateway.job_scheduler = SimpleNamespace(repository=repository)
    with pytest.raises(ListenerSetupReached):
        await gateway.setup_server()


def test_executor_database_profile_does_not_load_static_keys(auth_setup) -> None:
    from marie_server.__main__ import setup_server

    static = credential()
    auth_setup({'keys': [static]})
    setup_server(
        {
            'jtype': 'Flow',
            'auth': {'provider': 'database'},
            'scheduler': {
                'psql': dict(
                    hostname='db.invalid',
                    port=5432,
                    database='postgres',
                    username='executor',
                    password='',
                )
            },
        }
    )
    assert APIKeyManager.database_enabled()
    assert not APIKeyManager.get_keys()
    assert not APIKeyManager.is_valid(static['api_key'])


@pytest.mark.parametrize('provider', ['database', 'unsupported'])
def test_executor_rejects_mixed_auth(auth_setup, provider: str) -> None:
    with pytest.raises(BadConfigSource, match='auth.provider'):
        auth_setup({'provider': provider, 'keys': [credential()]})
    assert not APIKeyManager.get_keys()


def test_executor_requires_database_settings(auth_setup) -> None:
    with pytest.raises(BadConfigSource, match='scheduler.psql'):
        auth_setup({'provider': 'database'})


@pytest.mark.asyncio
async def test_executor_uses_the_gateway_registry_and_honors_revocation() -> None:
    import psycopg

    from marie.auth.provision import enroll
    from marie_server.__main__ import setup_server
    from tests.integration.scheduler._queue_consumer_harness import owned_database

    async with owned_database() as (_, conn, database):
        token = KeyGenerator.generate_key('mas_')
        with psycopg.connect(
            host=database['hostname'],
            port=database['port'],
            dbname=database['database'],
            user=database['username'],
        ) as registration:
            key_id = enroll(
                registration, 'executor-test', token, ['gateway:service'], []
            )
        setup_server(
            {'auth': {'provider': 'database'}, 'scheduler': {'psql': database}}
        )
        assert await APIKeyManager.authenticate(token) == token
        assert APIKeyManager.is_service(token)
        assert (
            await APIKeyManager.authenticate(KeyGenerator.generate_key('mas_')) is None
        )
        await conn.execute(
            'UPDATE marie_runtime.api_key SET enabled=false WHERE id=%s', key_id
        )
        assert await APIKeyManager.authenticate(token) is None
        assert not APIKeyManager.is_service(token)
