"""Signed tests against the pinned Studio starter archives and disposable services."""

from __future__ import annotations

import base64
import json
import os
import secrets
import subprocess
import time
import zipfile
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest
import yaml
from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.extensions.plugin_daemon_executor import MariePluginDaemonExecutor
from marie.kb.content import load_document_text
from marie.kb.item_state import KbItemScope
from marie.plugin_daemon import (
    PluginInvocationSpec,
    build_invocation_envelope,
    sign_envelope,
)
from marie.plugins.daemon_client import PluginDaemonClient
from marie.plugins.embedded import inspect_archive
from marie.storage import StorageManager
from marie.storage.s3_storage import S3StorageHandler
from tests.integration.plugins.test_plugin_daemon_executor_signed import (
    daemon_binary as daemon_binary,
)
from tests.unit.executor.extensions.test_datasource_sync import sync as sync

pytestmark = pytest.mark.skipif(
    not os.getenv('MARIE_STARTERS'), reason='Build Studio starter packages first'
)


def _runtime_archive(name: str, tmp_path: Path) -> Path:
    root = Path(os.environ['MARIE_STARTERS'])
    distribution = root / 'optional' / f'{name}.zip'
    catalog = json.loads((root / 'catalog.json').read_text())
    entry = next(row for row in catalog if row['name'] == name)
    assert sha256(distribution.read_bytes()).hexdigest() == entry['sha256']
    with zipfile.ZipFile(distribution) as archive:
        if 'plugin.json' not in archive.namelist():
            return distribution
        plugin = json.loads(archive.read('plugin.json'))
        assert plugin['name'] == name.replace('_', '-')
        assert plugin['version'] == entry['version']
        profile = plugin['extensions']['com.m3forge']
        assert profile['version'] == '1.0.0' and profile['kind'] == 'extension'
        payload = archive.read('com.m3forge/package.zip')
        assert sha256(payload).hexdigest() == profile['sha256']
    native = tmp_path / f'{name}.zip'
    native.write_bytes(payload)
    return native


@pytest.fixture
def signed(
    daemon_binary: Path, tmp_path: Path, unused_tcp_port: int
) -> Iterator[tuple[str, str]]:
    address = f'127.0.0.1:{unused_tcp_port}'
    url = 'http://' + address
    secret = secrets.token_hex(32)
    home = tmp_path / 'home'
    (home / '.aws').mkdir(parents=True)
    if endpoint := os.getenv('TEST_S3_ENDPOINT'):
        assert endpoint.startswith('http://127.0.0.1:')
        (home / '.aws/config').write_text(f'[default]\nendpoint_url = {endpoint}\n')
    env = dict(
        HOME=str(home),
        PATH=os.environ['PATH'],
        UV_CACHE_DIR=os.getenv('UV_CACHE_DIR', str(Path.home() / '.cache/uv')),
        MARIE_PLUGIN_STORAGE_ROOT=str(tmp_path / 'storage'),
        MARIE_PLUGIN_DAEMON_SIGNING_KEY_ID='test',
        MARIE_PLUGIN_DAEMON_SIGNING_SECRET=secret,
        MARIE_PLUGIN_DAEMON_DEV_INSECURE='false',
    )
    daemon = subprocess.Popen([str(daemon_binary), '--addr', address], env=env)
    try:
        for i in range(80):
            try:
                with urlopen(url + '/health', timeout=0.2):
                    break
            except OSError:
                if i == 79:
                    raise
                time.sleep(0.05)
        yield url, secret
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)


def install(
    signed: tuple[str, str], archive: Path, ids: dict[str, Any]
) -> dict[str, str]:
    url, secret = signed
    ref, digest = inspect_archive(str(archive))
    claims = dict(
        package_ref=ref,
        package_digest=digest,
        package_id=str(ids['package']),
        install_id=str(ids['install']),
        package_trust_level='community',
    )
    spec = PluginInvocationSpec(
        action_type='stub', action_id='runtime/install', **claims
    )
    envelope = sign_envelope(
        build_invocation_envelope(
            spec,
            payload={},
            organization_id=str(ids['organization']),
            workspace_id=str(ids['workspace']),
        ),
        key_id='test',
        secret=secret,
    )
    with urlopen(
        Request(
            url + '/v1/plugins/install',
            data=archive.read_bytes(),
            headers={'X-Marie-Envelope': json.dumps(envelope)},
        ),
        timeout=60,
    ) as response:
        assert response.status == 200
    return claims


@pytest.mark.timeout(120)
def test_cloud_sources_require_credentials(signed: tuple[str, str], tmp_path: Path) -> None:
    ids = {k: uuid4() for k in ('organization', 'workspace', 'package', 'install')}
    with PluginDaemonClient(
        base_url=signed[0],
        organization_id=str(ids['organization']),
        workspace_id=str(ids['workspace']),
        user_id=str(uuid4()),
        signing_key_id='test',
        signing_secret=signed[1],
    ) as client:
        for name in (
            'sharepoint_datasource', 'google_drive', 'confluence_datasource',
            'webdav', 'notion_datasource', 'onedrive_datasource',
            'azure_blob_datasource', 'google_cloud_storage',
            'github_datasource', 'gitlab_datasource', 'firecrawl_datasource',
            'box_datasource', 'dropbox_datasource',
        ):
            path = _runtime_archive(name, tmp_path)
            claims = install(signed, path, ids)
            with zipfile.ZipFile(path) as archive:
                manifest = yaml.safe_load(archive.read('marie-extension.yaml'))
            for ds in manifest['datasources']:
                spec = PluginInvocationSpec(
                    action_type='datasource', action_id=ds['ref'], **claims
                )
                frames = client.invoke(
                    spec,
                    dict(type='datasource', datasource=ds['ref'], configuration={}),
                    runtime_policy=manifest['runtimePolicy'],
                )
                assert frames[0]['type'] == 'error'
                assert frames[0]['data']['code'] == 'source_read_failed'


@pytest.mark.skipif(
    not (os.getenv('MARIE_KB_TEST_PORT') and os.getenv('TEST_S3_ENDPOINT')),
    reason='Requires disposable PostgreSQL and MinIO',
)
@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    'reader',
    [
        'aws_s3_storage',
        *[
            pytest.param(
                name,
                marks=pytest.mark.skipif(
                    os.getenv('MARIE_TEST_PUBLIC_READERS') != '1',
                    reason='Requires public HTTPS access',
                ),
            )
            for name in ('litecrawl', 'ndjson')
        ],
    ],
)
async def test_document_capture(
    sync: Any, signed: tuple[str, str], monkeypatch: pytest.MonkeyPatch, reader: str, tmp_path: Path
) -> None:
    from marie.kb.text import TextIndexStore

    pool, ids, _, old_worker, parameters, _, _ = sync
    endpoint = os.environ['TEST_S3_ENDPOINT']
    credentials = {
        'access_key_id': os.environ['MINIO_ROOT_USER'],
        'secret_access_key': os.environ['MINIO_ROOT_PASSWORD'],
        'region_name': 'us-east-1',
    }
    handler = S3StorageHandler(
        dict(
            endpoint_url=endpoint,
            region='us-east-1',
            access_key_id=credentials['access_key_id'],
            secret_access_key=credentials['secret_access_key'],
        ),
        prefix='S3_',
    )
    monkeypatch.setattr(StorageManager, '_PATH_HANDLERS', {'s3://': handler})
    s3 = handler.s3.meta.client
    for bucket in ('inbound', 'saved'):
        if bucket not in {b['Name'] for b in s3.list_buckets()['Buckets']}:
            s3.create_bucket(Bucket=bucket)
    key = 'intake/invoice.txt'
    archive = _runtime_archive(reader, tmp_path)
    claims = install(
        signed, archive, {**ids, 'workspace': '00000000-0000-0000-0000-000000000000'}
    )
    with zipfile.ZipFile(archive) as z:
        m = yaml.safe_load(z.read('marie-extension.yaml'))
    ds = m['datasources'][0]
    config = dict(bucket='inbound', key=key)
    if reader != 'aws_s3_storage':
        assert not m['providers'][0]['credentials']
        config = {
            param['key']: param['default']
            for param in ds['configurationSchema']['parameters']
        }
    digest = sha256(archive.read_bytes()).hexdigest()
    root = Path(old_worker._env['MARIE_EXTENSION_PACKAGE_STORE'])
    (root / str(ids['organization']) / f'{digest}.zip').write_bytes(
        archive.read_bytes()
    )
    provider = uuid4()
    await pool.execute(
        'UPDATE marie_runtime.datasource_grants SET workspace_id=NULL,source_digest=$1,package_ref=$2,datasource_ref=$3,output_schema=$4::jsonb,provider_id=$5,runtime_policy=$6::jsonb',
        digest,
        claims['package_ref'],
        ds['ref'],
        json.dumps(ds['outputSchema']),
        provider,
        json.dumps(m['runtimePolicy']),
    )
    await pool.execute(
        'UPDATE marie_scheduler.kb_source SET datasource_ref=$1,dataset_inputs=$2::jsonb',
        ds['ref'],
        json.dumps(config),
    )
    for requirement in m['providers'][0]['credentials']:
        k = requirement['key']
        slot = uuid4()
        monkeypatch.setenv('TEST_' + k, credentials[k])
        await pool.execute(
            'INSERT INTO marie_runtime.plugin_credential_slots VALUES($1,$2,$3,true)',
            slot,
            provider,
            k,
        )
        await pool.execute(
            "INSERT INTO marie_runtime.plugin_credential_grants VALUES($1,$2,$3,$4,$5,'workspace',NULL,$6)",
            uuid4(),
            slot,
            ids['organization'],
            ids['install'],
            ids['workspace'],
            'env:TEST_' + k,
        )
    worker = MariePluginDaemonExecutor(
        storage={'s3': {'enabled': False, 'bucket_name': 'saved'}},
        daemon_url=signed[0],
        start=False,
        env={**old_worker._env, 'MARIE_PLUGIN_DAEMON_SIGNING_SECRET': signed[1]},
    )
    worker._datasource_pool = pool

    if reader != 'aws_s3_storage':
        assert not await pool.fetch(
            'SELECT * FROM marie_runtime.plugin_credential_grants'
        )
        await worker.invoke_plugin(DocList[TextDoc](), parameters)
        rows = await pool.fetch('SELECT * FROM marie_scheduler.kb_item_state')
        expected = ['python'] if reader == 'litecrawl' else ['foo', 'hello']
        assert len(rows) == len(expected)
        store = TextIndexStore(pool)
        for row in rows:
            scope = KbItemScope(
                str(ids['tenant']),
                str(ids['index']),
                str(ids['source']),
                row['item_id'],
            )
            text, ref = load_document_text(row['input_ref'])
            await store.replace(scope, str(row['indexing_dag_id']), text, ref)
        for term in expected:
            hits = await store.search(scope.tenant_id, scope.index_id, term)
            assert any(term in hit['content'].lower() for hit in hits)
        return

    async def execute() -> Any:
        await worker.invoke_plugin(DocList[TextDoc](), parameters)
        rows = await pool.fetch('SELECT * FROM marie_scheduler.kb_item_state')
        assert len(rows) == 1
        return rows[0]

    s3.put_object(Bucket='inbound', Key=key, Body=b'Invoice 42')
    first = await execute()
    store = TextIndexStore(pool)
    scope = KbItemScope(
        str(ids['tenant']), str(ids['index']), str(ids['source']), first['item_id']
    )

    async def index(row: Any) -> None:
        text, ref = load_document_text(row['input_ref'])
        await store.replace(scope, str(row['indexing_dag_id']), text, ref)
        hits = await store.search(scope.tenant_id, scope.index_id, 'invoice')
        assert [hit['content'] for hit in hits] == [text]

    await index(first)
    assert load_document_text(first['input_ref'])[0] == 'Invoice 42'
    assert (await execute())['indexing_dag_id'] == first['indexing_dag_id']
    s3.put_object(Bucket='inbound', Key=key, Body=b'Invoice 43')
    update = await execute()
    assert update['indexing_dag_id'] != first['indexing_dag_id']
    assert load_document_text(update['input_ref'])[0] == 'Invoice 43'
    await index(update)
    s3.delete_object(Bucket='inbound', Key=key)
    assert (await execute())['state'] == 'removed'
    assert not await store.search(scope.tenant_id, scope.index_id, 'invoice')
    await pool.execute('DELETE FROM marie_runtime.plugin_credential_grants')
    with pytest.raises(ValueError, match='credential binding'):
        await execute()


@pytest.mark.parametrize('name', ['qrcode', 'chart', 'echarts', 'wikipedia', 'arxiv', 'pubmed',
                                  'devdocs', 'hackernews', 'rss-reader', 'md2docx',
                                  'qrcode-barcode-scanner', 'duckduckgo'])
def test_starter_tool(signed: tuple[str, str], name: str, tmp_path: Path) -> None:
    public = name in ('wikipedia', 'arxiv', 'pubmed', 'devdocs', 'hackernews', 'rss-reader', 'duckduckgo')
    if public and not os.getenv('MARIE_TEST_PUBLIC_READERS'):
        pytest.skip('Public search requests are opt-in')
    ids = {k: uuid4() for k in ('organization', 'workspace', 'package', 'install')}
    path = _runtime_archive(name, tmp_path)
    claims = install(signed, path, ids)
    with zipfile.ZipFile(path) as archive:
        manifest = yaml.safe_load(archive.read('marie-extension.yaml'))
    provider = manifest['providers'][0]
    assert not provider['credentials']
    assert manifest['permissions']['network']['enabled'] is public
    with PluginDaemonClient(
        base_url=signed[0], organization_id=str(ids['organization']),
        workspace_id=str(ids['workspace']), user_id=str(uuid4()),
        signing_key_id='test', signing_secret=signed[1],
    ) as client:
        for tool in provider['tools']:
            args = {p['key']: p['default'] for schema in ('invocationSchema', 'configurationSchema')
                    for p in tool[schema]['parameters']}
            frames = client.invoke(
                PluginInvocationSpec(action_type='tool', action_id=tool['ref'], **claims),
                dict(type='tool', action='invoke_tool', provider=provider['providerId'],
                     tool=tool['name'], tool_parameters=args),
                runtime_policy=manifest['runtimePolicy'],
            )
            assert [f['type'] for f in frames] == ['stream', 'end'], frames[0].get('error') or frames[0]['type']
            result = frames[0]['data']
            if public:
                assert 1 <= len(result['results']) <= (20 if name == 'rss-reader' else 5)
                assert result['results'][0]['url'].startswith('https://')
            elif name == 'md2docx':
                import io
                with zipfile.ZipFile(io.BytesIO(base64.b64decode(result['content_base64']))) as doc:
                    assert b'Review report' in doc.read('word/document.xml')
            elif name == 'qrcode-barcode-scanner':
                assert result['codes'][0]['text'] == 'Marie'
            elif name == 'echarts':
                assert result['option']['series'][0]['type'] == tool['name'].split('_')[0]
            else:
                assert base64.b64decode(result['content_base64']).startswith(b'\x89PNG')


def _forge_packages() -> list[str]:
    if not (build := os.getenv('MARIE_STARTERS')):
        return []
    catalog = json.loads((Path(build) / 'catalog.json').read_text())
    return [r['name'] for r in catalog if r['name'].startswith('forge-')]


@pytest.mark.parametrize('package', _forge_packages())
def test_forge_lookup(
    signed: tuple[str, str], tmp_path: Path, package: str
) -> None:
    path = _runtime_archive(package, tmp_path)
    with zipfile.ZipFile(path) as archive:
        manifest = yaml.safe_load(archive.read('marie-extension.yaml'))
        service = json.loads(archive.read('routes.json'))
    provider = manifest['providers'][0]
    public = service.get('auth') == 'public'
    assert bool(provider['credentials']) != public
    if public and not os.getenv('MARIE_TEST_PUBLIC_READERS'):
        pytest.skip('Public search requests are opt-in')
    ids = {k: uuid4() for k in ('organization', 'workspace', 'package', 'install')}
    claims = install(signed, path, ids)
    with PluginDaemonClient(
        base_url=signed[0],
        organization_id=str(ids['organization']),
        workspace_id=str(ids['workspace']),
        user_id=str(uuid4()),
        signing_key_id='test',
        signing_secret=signed[1],
    ) as client:
        for tool in provider['tools']:
            args = {
                p['key']: p.get('default', 'sample')
                for p in tool['invocationSchema']['parameters']
                if p['required']
            }
            frames = client.invoke(
                PluginInvocationSpec(
                    action_type='tool', action_id=tool['ref'], **claims
                ),
                dict(
                    type='tool',
                    action='invoke_tool',
                    provider=provider['providerId'],
                    tool=tool['name'],
                    tool_parameters=args,
                ),
                runtime_policy=manifest['runtimePolicy'],
            )
            if public:
                assert [f['type'] for f in frames] == ['stream', 'end']
                assert frames[0]['data']['source'] == service['host']
                assert frames[0]['data']['items']
            else:
                assert frames[0]['type'] == 'error'
                assert frames[0]['data']['code'] == 'tool_failed'
