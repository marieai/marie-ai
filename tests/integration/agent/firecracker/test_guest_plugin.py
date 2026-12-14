"""Exercise a real guest-mode daemon in private scratch with synthetic documents."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from deploy.marie_sandbox.plugin_handler import invoke_plugin
from deploy.marie_sandbox.protocol import plugin_stop
from marie.executor.agent.sandbox_artifacts import (
    build_plugin_request,
    validate_plugin_response,
)
from marie.executor.agent.sandbox_contracts import Binding, Claim, ClaimInput
from marie.plugins.embedded import inspect_archive
from marie.plugins.sandbox_artifacts import StagedResult

Program = tuple[Claim, Binding, bytes]
Prepare = Callable[..., Program]

DAEMON = Path(__file__).resolve().parents[4] / 'packages/marie-plugin-daemon'

SCRIPT = """
import hashlib,json,os,sys
from pathlib import Path
assert sys.argv==['main']
assert not any(name.startswith('MARIE_') for name in os.environ)
assert not set(os.environ).intersection({'AWS_ACCESS_KEY_ID','AWS_SECRET_ACCESS_KEY','AWS_SESSION_TOKEN','GOOGLE_APPLICATION_CREDENTIALS'})
print(json.dumps(dict(session_id='',event='heartbeat',data=None)),flush=True)
seen=set()
for line in sys.stdin:
    request=json.loads(line)
    sid=request['session_id']
    assert sid not in seen
    seen.add(sid)
    params=request['data']
    def send(kind,value):
        print(json.dumps(dict(session_id=sid,event='session',data=dict(type=kind,data=value))),flush=True)
    if params['action']=='capabilities':
        assert len(seen)==1
        send('stream',dict(ready=True,schema_version='1.0',plugin_version='1',formats=[dict(
            canonical_format='md',aliases=[],extensions=[],mime_types=[],intents=['semantic'],result_kinds=['semantic_document'],providers=['fixture'])]))
    elif params['action']=='extract':
        assert len(seen)==2
        data=Path(params['path']).read_bytes()
        assert data==b'synthetic'
        output=Path(params['output_dir'])/'doc.md'
        output.write_bytes(data)
        send('stream',dict(schema_version='1.0',outcome='success',result_kind='semantic_document',
            provenance=dict(provider='fixture',provider_version='1',canonical_format='md'),
            artifact=dict(path=str(output),media_type='text/markdown',size_bytes=len(data),sha256=hashlib.sha256(data).hexdigest())))
    elif params['action']=='validate':
        assert set(params)=={'action','input'} and len(seen)==1
        assert set(json.loads(params['input'][0]['json']))=={'outcome','sha256'}
        send('stream',dict(valid=True))
    send('end',{})
"""


WASM_VALIDATOR = SCRIPT.replace(
    "        send('stream',dict(valid=True))",
    """
        import socket,wasmtime
        for forbidden in [Path('/opt/marie/plugin-verification.pub'),Path.home()/'input'/'document.md']:
            try:
                forbidden.read_bytes()
            except OSError:
                pass
            else:
                raise AssertionError('access outside validator')
        try:
            socket.create_connection(('127.0.0.1',29091),timeout=0.5).close()
        except OSError:
            pass
        else:
            raise AssertionError('unexpected connection')
        config=wasmtime.Config()
        config.memory_init_cow=False
        store=wasmtime.Store(wasmtime.Engine(config))
        module=wasmtime.Module(store.engine,Path('validator.wasm').read_bytes())
        verify=wasmtime.Instance(store,module,[]).exports(store)['validate']
        digest=json.loads(params['input'][0]['json'])['sha256']
        send('stream',dict(json=json.dumps({'valid':bool(verify(store,len(digest)))})))
""",
)


@pytest.fixture(scope='module')
def daemon(tmp_path_factory: pytest.TempPathFactory) -> Path:
    binary = tmp_path_factory.mktemp('daemon') / 'marie-plugin-daemon'
    subprocess.run(
        ['go', 'build', '-o', str(binary), './cmd/server'], cwd=DAEMON, check=True
    )
    return binary


@pytest.fixture
def prepare(daemon: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Prepare:
    key = Ed25519PrivateKey.generate()
    monkeypatch.setenv(
        'MARIE_SANDBOX_PLUGIN_VERIFY_KEY',
        base64.b64encode(key.public_key().public_bytes_raw()).decode(),
    )
    monkeypatch.setenv('MARIE_SANDBOX_PLUGIN_DAEMON', str(daemon))
    monkeypatch.setenv('MARIE_SANDBOX_PLUGIN_ROOT', str(tmp_path))
    monkeypatch.setenv('MARIE_SANDBOX_PLUGIN_PYTHON', '/usr/bin/python3')

    def build(
        *,
        script: str | None = SCRIPT,
        boxed: bool = False,
        validator: bool = False,
        hook: str = '',
        file_type: str = 'md',
        timeout: float = 10,
        wasm: bool = False,
    ) -> Program:
        packages = []
        for name in ['document-extraction'] + (['validator'] if validator else []):
            path = tmp_path / f'{name}.zip'
            with zipfile.ZipFile(path, 'w') as package:
                package.writestr(
                    'marie-extension.yaml',
                    f"""metadata:
  author: marie
  id: ext.marie.{name}
  name: {name}
  version: 1.0.0
runtime:
  type: python_source
  language: python
  entrypoint: main
{hook}
""",
                )
                if name == 'validator' and wasm:
                    package.writestr('main.py', WASM_VALIDATOR)
                    # (func (export "validate") (param i32) (result i32) local.get 0 i32.const 64 i32.eq)
                    package.writestr(
                        'validator.wasm',
                        bytes.fromhex(
                            '0061736d0100000001060160017f017f03020100070c010876616c696461746500000a0a010800200041c000460b'
                        ),
                    )
                elif wasm:
                    # Create a reachable private canary inside this VM. The Box
                    # validator must be unable to reach it from its namespace.
                    package.writestr(
                        'main.py',
                        """
import socket
listener=socket.socket()
listener.bind(('127.0.0.1',29091))
listener.listen(2)
socket.create_connection(('127.0.0.1',29091),timeout=0.5).close()
"""
                        + SCRIPT,
                    )
                elif script is not None:
                    package.writestr('main.py', script)
                else:
                    source = DAEMON.parent / 'marie-plugin-document-extraction'
                    package.write(source / 'main.py', 'main.py')
                    for module in (source / 'marie_plugins').rglob('*.py'):
                        package.write(module, module.relative_to(source))
                    package.writestr(
                        'markitdown.py',
                        """
from pathlib import Path
class MarkItDown:
    def convert(self,path):
        return Path(path).read_text()
""",
                    )
                    package.writestr(
                        'markitdown-1.dist-info/METADATA',
                        'Name: markitdown\nVersion: 1\n',
                    )
                    monkeypatch.setenv('MARIE_SANDBOX_PLUGIN_PYTHON', sys.executable)
            digest = inspect_archive(str(path))[1].split(':')[1]
            path.rename(tmp_path / f'{digest}.zip')
            secondary = name == 'validator'
            item = dict(
                package=f'marie/{name}',
                digest=digest,
                actions=['validate'] if secondary else ['capabilities', 'extract'],
                policy='direct',
            )
            if (boxed and not validator) or (secondary and boxed):
                profile = (
                    (DAEMON / 'testdata/sandbox-box.toml')
                    .read_text()
                    .replace('"/opt/agent", ', '')
                    .replace('"/opt/agent/lib/python3.12/site-packages", ', '')
                    .encode()
                )
                policy = hashlib.sha256(profile).hexdigest()
                (tmp_path / f'{policy}.toml').write_bytes(profile)
                item.update(policy='box', policy_digest=policy)
            packages.append(item)
        binding = Binding(
            organization_id=uuid4(),
            route='extract_t://document/extract',
            runtime=dict(
                provider='self_hosted', profile='test', profile_digest='a' * 64
            ),
            image_digest='b' * 64,
            max_input_bytes=4096,
            max_output_bytes=4096,
            timeout_seconds=10,
            target=dict(
                contract='plugin',
                entry='marie/document-extraction:extract',
                packages=packages,
            ),
        )
        claim = Claim.bind(
            ClaimInput(
                job_id=uuid4(),
                run_attempt_id=uuid4(),
                run_owner='worker',
                organization_id=binding.organization_id,
                route=binding.route,
                dispatch_epoch=1,
                worker_incarnation=uuid4(),
                host_id='leaf',
                input_digest='c' * 64,
            ),
            binding,
        )
        request = build_plugin_request(
            claim,
            binding,
            b'synthetic',
            file_type=file_type,
            expires_at=time.time() + timeout,
            signing_key=key.private_bytes_raw(),
        )
        return claim, binding, request

    return build


def execute(claim: Claim, binding: Binding, request: bytes) -> StagedResult:
    result = invoke_plugin(
        binding.model_dump(mode='json'), str(claim.handle.attempt_id), request
    )
    assert b'/tmp/' not in result
    return validate_plugin_response(claim, binding, request, result)


def test_binary_child_stays_in_guest(
    prepare: Prepare, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = subprocess.Popen
    starts = []

    def record(args: list[str], **kwargs) -> subprocess.Popen:
        starts.append(args)
        return original(args, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', record)
    first = prepare(validator=True)
    assert not starts
    assert execute(*first).content == 'synthetic'
    assert len(starts) == 1 and starts[0][1] == '--attempt-v1'
    second = prepare(validator=True)
    assert execute(*second).content == 'synthetic'
    assert len(starts) == 2 and starts[0][2:4] != starts[1][2:4]


def test_refuse_mutated_grant_or_attempt(
    prepare: Prepare, monkeypatch: pytest.MonkeyPatch
) -> None:
    claim, binding, request = prepare()
    monkeypatch.setattr(
        subprocess, 'Popen', lambda *a, **kw: pytest.fail('unexpected launch')
    )
    changed = json.loads(request)
    changed['grant']['workspaceId'] = str(uuid4())
    with pytest.raises(ValueError):
        execute(claim, binding, json.dumps(changed).encode())
    with pytest.raises(ValueError):
        invoke_plugin(binding.model_dump(mode='json'), str(uuid4()), request)
    changed = json.loads(request)
    changed['document'] = base64.b64encode(b'other').decode()
    with pytest.raises(ValueError):
        execute(claim, binding, json.dumps(changed).encode())


@pytest.mark.parametrize(
    'failure',
    ['callback', 'error', 'setup', 'tamper', 'duplicate', 'malformed', 'cross_session'],
)
def test_denial_is_terminal(prepare: Prepare, failure: str, tmp_path: Path) -> None:
    script = SCRIPT
    hook = ''
    if failure in {'callback', 'error'}:
        script = script.replace(
            "send('end',{})",
            f"send('{'invoke' if failure == 'callback' else 'error'}',{{}})",
        )
    if failure == 'malformed':
        script = script.replace('assert len(seen)==1', "print('bad-frame',flush=True)")
    if failure == 'cross_session':
        script = script.replace(
            'assert len(seen)==1', "old=sid; sid='foreign'; send('invoke',{}); sid=old"
        )
    if failure == 'duplicate':
        script = script.replace("send('end',{})", "send('stream',{}); send('end',{})")
    if failure == 'setup':
        hook = '  setup: setup.py'
    args = prepare(script=script, hook=hook)
    if failure == 'tamper':
        with zipfile.ZipFile(next(tmp_path.glob('*.zip')), 'a') as package:
            package.writestr('unexpected.py', '')
    with pytest.raises(RuntimeError):
        execute(*args)


@pytest.mark.skipif(
    not os.environ.get('MARIE_SANDBOX_PLUGIN_BOX'),
    reason='requires installed Box runtime',
)
@pytest.mark.parametrize('validator', [False, True])
def test_actual_box(prepare: Prepare, validator: bool) -> None:
    assert execute(*prepare(boxed=True, validator=validator)).content == 'synthetic'


def test_real_document_handler_with_fixture_provider(prepare: Prepare) -> None:
    staged = execute(*prepare(script=None, file_type='html'))
    assert (
        staged.content == 'synthetic'
        and staged.result.provenance.provider == 'markitdown'
    )
    no_content = execute(*prepare(script=None, file_type='unknown'))
    assert no_content.result.outcome == 'not_extractable' and no_content.content == ''


def test_no_replay_after_loss(
    prepare: Prepare, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = prepare()
    calls = []

    def fail(*_: object) -> None:
        calls.append(1)
        raise TimeoutError('lost reply')

    monkeypatch.setattr('deploy.marie_sandbox.plugin_handler._run', fail)
    with pytest.raises(TimeoutError):
        execute(*args)
    with pytest.raises(ValueError):
        execute(*args)
    assert calls == [1]


@pytest.mark.parametrize('http_deadline', [False, True])
def test_timeout_reaps_process_group(
    prepare: Prepare, tmp_path: Path, http_deadline: bool
) -> None:
    child = tmp_path / 'child'
    script = SCRIPT.replace(
        'assert len(seen)==2',
        f"""import subprocess,time
        proc=subprocess.Popen(['/usr/bin/sleep','15'])
        Path({str(child)!r}).write_text(str(proc.pid))
        time.sleep(15)""",
    )
    if http_deadline:
        args = prepare(script=script, timeout=9)
        token = plugin_stop.set((Event(), time.monotonic() + 1))
        try:
            with pytest.raises(TimeoutError, match='cancelled'):
                execute(*args)
        finally:
            plugin_stop.reset(token)
    else:
        with pytest.raises((RuntimeError, TimeoutError)):
            execute(*prepare(script=script, timeout=1))
    stat = Path('/proc') / child.read_text() / 'stat'
    assert not stat.exists() or stat.read_text().split()[2] == 'Z'


def test_plugin_kvm(prepare: Prepare, daemon: Path, tmp_path: Path) -> None:
    """Install a fresh verification pin in a disposable copy of a local KVM image."""
    import shutil

    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.sandbox_channel import Boot, connect_guest, exchange

    location = os.getenv('MARIE_SANDBOX_TEST_PLUGIN_KVM')
    if not location:
        pytest.skip('requires a disposable KVM image with the guest plugin runtime')
    assets = Path(location)
    manifest = (assets / 'profile.json').read_bytes()
    profile = json.loads(manifest)
    assert profile['capability'] == 'sandbox'
    for name in ('rootfs', 'kernel', 'firecracker'):
        with (assets / name).open('rb') as source:
            assert (
                hashlib.file_digest(source, 'sha256').hexdigest()
                == profile[name + '_sha256']
            )
    root = tmp_path / 'guest'
    subprocess.run(
        ['unsquashfs', '-no-progress', '-d', str(root), str(assets / 'rootfs')],
        check=True,
    )
    catalog = root / 'opt/marie/plugins'
    catalog.mkdir(parents=True, exist_ok=True)
    keys = Ed25519PrivateKey.generate()
    (catalog.parent / 'plugin-verification.pub').write_bytes(
        base64.b64encode(keys.public_key().public_bytes_raw())
    )
    shutil.copy2(daemon, root / 'usr/local/bin/marie-plugin-daemon')
    for module in ('protocol.py', 'plugin_handler.py'):
        shutil.copy2(
            DAEMON.parents[1] / 'deploy/marie_sandbox' / module,
            root / 'app/deploy/marie_sandbox' / module,
        )
    template = (DAEMON / 'testdata/sandbox-box.toml').read_bytes()
    policy = hashlib.sha256(template).hexdigest()
    (catalog / f'{policy}.toml').write_bytes(template)
    _, mixed, _ = prepare(boxed=True, validator=True, wasm=True)
    _, primary, _ = prepare()
    for package in mixed.target.packages + primary.target.packages:
        shutil.copy2(tmp_path / f'{package.digest}.zip', catalog)
    image = tmp_path / 'test-rootfs'
    subprocess.run(
        [
            'mksquashfs',
            str(root),
            str(image),
            '-all-root',
            '-no-xattrs',
            '-processors',
            '4',
            '-comp',
            'zstd',
            '-Xcompression-level',
            '2',
            '-no-progress',
        ],
        check=True,
    )
    with image.open('rb') as stream:
        image_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    directory = tmp_path / 'run'
    directory.mkdir()
    runner = FirecrackerRunner(
        assets / 'firecracker', assets / 'kernel', image, directory
    )
    for boxed, validator in [(False, False), (True, False), (True, True)]:
        initial, binding, _ = prepare(boxed=boxed, validator=validator, wasm=validator)
        runtime = binding.runtime.model_copy(
            update=dict(
                profile=profile['profile'],
                profile_digest=hashlib.sha256(manifest).hexdigest(),
            )
        )
        packages = tuple(
            pkg.model_copy(update=dict(policy_digest=policy))
            if pkg.policy == 'box'
            else pkg
            for pkg in binding.target.packages
        )
        target = binding.target.model_copy(update=dict(packages=packages))
        binding = binding.model_copy(
            update=dict(
                runtime=runtime,
                image_digest=image_digest,
                target=target,
                timeout_seconds=30.0,
            )
        )
        claim = Claim.bind(initial.claim_input, binding)
        boot = Boot.create(
            binding.model_dump(mode='json'), str(claim.handle.attempt_id)
        )
        drive = tmp_path / boot.attempt
        drive.write_bytes(boot.drive())
        with runner.open(30, input_image=drive) as sock:
            session = connect_guest(sock, boot)
            request = build_plugin_request(
                claim,
                binding,
                b'synthetic',
                file_type='md',
                expires_at=time.time() + 29,
                signing_key=keys.private_bytes_raw(),
            )
            response = exchange(sock, session, boot, request)
            staged = validate_plugin_response(claim, binding, request, response)
            assert staged.content == 'synthetic'
        assert not list(directory.iterdir())
