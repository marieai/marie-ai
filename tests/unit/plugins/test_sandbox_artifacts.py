"""The worker only accepts a correlated, bounded terminal artifact."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from deploy.marie_sandbox.plugin_handler import read_artifact, verify_request
from marie.executor.agent.sandbox_artifacts import (
    build_plugin_request,
    validate_plugin_response,
)
from marie.executor.agent.sandbox_contracts import (
    Binding,
    Claim,
    ClaimInput,
    load_deployment,
    resolve_binding,
)
from marie.plugins.sandbox_artifacts import (
    PluginReceipt,
    PluginRequest,
    validate_receipt,
)

Fixture = tuple[Claim, Binding, bytes, dict]


@pytest.fixture
def signed(monkeypatch: pytest.MonkeyPatch) -> Fixture:
    key = Ed25519PrivateKey.generate()
    monkeypatch.setenv(
        'MARIE_SANDBOX_PLUGIN_VERIFY_KEY',
        base64.b64encode(key.public_key().public_bytes_raw()).decode(),
    )
    deployment = load_deployment(
        (
            Path(__file__).resolve().parents[3]
            / 'tests/fixtures/sandbox/plugins.yml'
        ).read_text()
    )
    binding = resolve_binding(
        deployment,
        'extract_t://document/extract',
        'marie/document-extraction:extract',
        organization_id=uuid4(),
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
            input_digest='a' * 64,
        ),
        binding,
    )
    request = build_plugin_request(
        claim,
        binding,
        b'synthetic',
        file_type='md',
        expires_at=time.time() + 45,
        signing_key=key.private_bytes_raw(),
    )
    grant = verify_request(
        binding.model_dump(mode='json'), str(claim.handle.attempt_id), request
    )
    data = b'example'
    digest = hashlib.sha256(data).hexdigest()
    receipt = {
        k: grant[k]
        for k in (
            'organizationId',
            'requestId',
            'attemptId',
            'inputGeneration',
            'outputId',
            'bindingDigest',
            'action',
        )
    }
    receipt.update(
        version='plugin_receipt_v1',
        outputGeneration=digest,
        digest=digest,
        length=len(data),
        status='success',
        result=dict(
            schema_version='1.0',
            outcome='success',
            result_kind='semantic_document',
            provenance=dict(
                provider='test', provider_version='1', canonical_format='md'
            ),
            artifact=dict(
                path='document',
                media_type='text/markdown',
                sha256=digest,
                size_bytes=len(data),
            ),
        ),
        capabilities=dict(
            schema_version='1.0',
            plugin_version='1',
            ready=True,
            formats=[
                dict(
                    canonical_format='md',
                    aliases=[],
                    extensions=[],
                    mime_types=[],
                    intents=['semantic'],
                    result_kinds=['semantic_document'],
                    providers=['test'],
                )
            ],
        ),
    )
    return (
        claim,
        binding,
        request,
        dict(receipt=receipt, data=base64.b64encode(data).decode()),
    )


def test_roundtrip(signed: Fixture) -> None:
    claim, binding, request, response = signed
    staged = validate_plugin_response(
        claim, binding, request, json.dumps(response).encode()
    )
    assert staged.content == 'example'
    assert staged.result.artifact.path == 'document'
    grant = PluginRequest.model_validate_json(request).grant
    receipt = PluginReceipt.model_validate(response['receipt'])
    assert validate_receipt(grant, receipt, [b'ex', b'ample']) == staged
    for chunks in ([b'ex'], [b'example', b'!'], [b'exampl!']):
        with pytest.raises(ValueError):
            validate_receipt(grant, receipt, chunks)


@pytest.mark.parametrize(
    'swap',
    [
        'path',
        'digest',
        'organizationId',
        'outputId',
        'status',
        'outputGeneration',
        'inputGeneration',
        'length',
        'requestId',
        'attemptId',
        'bindingDigest',
        'action',
    ],
)
def test_reject_guest_path_and_digest_swap(signed: Fixture, swap: str) -> None:
    claim, binding, request, response = signed
    receipt = response['receipt']
    if swap == 'path':
        receipt['result']['artifact']['path'] = '/tmp/guest'
    elif swap == 'length':
        receipt['length'] += 1
    elif swap == 'status':
        receipt['status'] = 'not_extractable'
    elif swap in ('organizationId', 'requestId', 'attemptId'):
        receipt[swap] = str(uuid4())
    else:
        receipt[swap] = 'f' * 64
    with pytest.raises(ValueError):
        validate_plugin_response(claim, binding, request, json.dumps(response).encode())


def test_reject_duplicate_frame_and_wrong_claim(signed: Fixture) -> None:
    claim, binding, request, response = signed
    raw = json.dumps(response).encode()
    for malformed in (raw + raw, b'{"data":"",' + raw[1:]):
        with pytest.raises(ValueError):
            validate_plugin_response(claim, binding, request, malformed)
    stale = claim.model_copy(update={'binding_digest': 'd' * 64})
    with pytest.raises(ValueError):
        validate_plugin_response(stale, binding, request, raw)


def test_reject_link_and_traversal(tmp_path: Path) -> None:
    doc = tmp_path / 'file'
    doc.write_bytes(b'a')
    link = tmp_path / 'link'
    link.symlink_to(doc)
    for path in (str(link), str(tmp_path) + '/../file', '/etc/hosts', '../file'):
        with pytest.raises((OSError, ValueError)):
            read_artifact(tmp_path, path, 1)
    assert read_artifact(tmp_path, str(doc), 1) == b'a'
    doc.write_bytes(b'ab')
    with pytest.raises(ValueError):
        read_artifact(tmp_path, str(doc), 1)


def test_expiry_during_staging_and_changed_capability(
    signed: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    claim, binding, request, response = signed
    grant = PluginRequest.model_validate_json(request).grant
    receipt = PluginReceipt.model_validate(response['receipt'])
    response['receipt']['capabilities']['formats'][0]['providers'] = ['unknown']
    with pytest.raises(ValueError):
        validate_plugin_response(claim, binding, request, json.dumps(response).encode())

    def stale() -> Iterator[bytes]:
        yield b'example'
        monkeypatch.setattr(time, 'time', lambda: grant.expiresAt / 1000 + 1)

    with pytest.raises(ValueError):
        validate_receipt(grant, receipt, stale())


def test_binary_child_does_not_resolve_host_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from marie.plugins.sandbox_artifacts import check_plugin_metadata

    deployment = load_deployment(
        (
            Path(__file__).resolve().parents[3]
            / 'tests/fixtures/sandbox/plugins.yml'
        ).read_text()
    )
    plugins = [
        dict(
            package=entry.package,
            path='/absent/guest-package.zip',
            actions=list(entry.actions),
            discovery='binary_child',
        )
        for entry in deployment.bindings[0].packages
    ]
    monkeypatch.setattr(
        subprocess, 'Popen', lambda *a, **kw: pytest.fail('host launch')
    )
    check_plugin_metadata(plugins, deployment)
    for patch in (
        {'discovery': 'sidecar_proxy'},
        {'actions': ['extract']},
        {'credentials': []},
    ):
        with pytest.raises(ValueError):
            check_plugin_metadata([{**plugins[0], **patch}, plugins[1]], deployment)
