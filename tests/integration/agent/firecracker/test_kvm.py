"""Run invoice review and resume in fresh VMs from the shared sandbox release."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import pytest

from deploy.firecracker.runner import FirecrackerRunner
from deploy.firecracker.sandbox_channel import Boot, connect_guest, exchange
from marie.executor.agent import AGENT_ENDPOINT, sandbox_contracts
from marie.executor.agent.sandbox_contracts import AttemptDeployment, resolve_binding


@pytest.fixture
def invoice_vm(tmp_path, monkeypatch):
    assets = os.getenv('MARIE_SANDBOX_TEST_KVM')
    if not assets:
        pytest.skip('Set MARIE_SANDBOX_TEST_KVM to the shared sandbox-canary build')
    assets = Path(assets)
    runs = tmp_path / 'runs'
    runs.mkdir()
    runner = FirecrackerRunner(
        assets / 'firecracker', assets / 'kernel', assets / 'rootfs', runs
    )
    monkeypatch.setattr(sandbox_contracts, 'RELEASE_DIR', assets / 'releases')
    deployment = AttemptDeployment.from_config(
        dict(
            release='sandbox-canary', workloads=['invoice'], input_roots={'invoice': tmp_path}
        )
    )
    binding = resolve_binding(
        deployment, AGENT_ENDPOINT, 'invoice', organization_id=uuid4()
    )

    def invoke(payload):
        boot = Boot.create(binding.model_dump(mode='json'), str(uuid4()))
        request = {
            'task': 'Review both proposed invoice notes.',
            'system_message': 'Review',
            'workload': 'invoice',
            'model': 'invoice-test',
            'invoice': payload,
        }
        with NamedTemporaryFile(dir=tmp_path) as drive:
            drive.write(boot.drive())
            drive.flush()
            with runner.open(45, input_image=Path(drive.name)) as connection:
                key = connect_guest(connection, boot)
                result = exchange(connection, key, boot, json.dumps(request).encode())
        assert not list(runs.iterdir())
        return json.loads(result)

    return invoke


@pytest.fixture
def pdf_bytes(tmp_path):
    from reportlab.pdfgen.canvas import Canvas

    path = tmp_path / 'invoice.pdf'
    canvas = Canvas(str(path))
    canvas.drawString(72, 720, 'Invoice total 119.25')
    canvas.save()
    return path.read_bytes()


@pytest.mark.parametrize('first_approved', [True, False])
def test_invoice_two_waits_in_three_release_guests(
    invoice_vm, pdf_bytes, first_approved
):
    result = invoice_vm({'pdf': base64.b64encode(pdf_bytes).decode()})
    for expected_call, approved in [
        ('call_first', first_approved),
        ('call_second', True),
    ]:
        assert result['tool_use_id'] == expected_call
        assert result['name'] == 'publish_invoice_note'
        before = result['snapshot']['data']['messages']
        payload = {
            k: result[k]
            for k in ('snapshot', 'interrupt_id', 'tool_use_id', 'name', 'arguments')
        }
        result = invoice_vm(
            {
                **payload,
                'approved': approved,
                'receipt': {'effect_id': expected_call} if approved else None,
            }
        )
        assert result['published_call'] == (expected_call if approved else None)
        if 'snapshot' in result:
            assert result['snapshot']['data']['messages'][: len(before)] == before
    assert result['text'].strip() == 'Both invoice review decisions were processed.'


def test_invoice_changed_binding_rejected_by_release_guest(invoice_vm, pdf_bytes):
    result = invoice_vm({'pdf': base64.b64encode(pdf_bytes).decode()})
    result.update(
        approved=True, receipt={'effect_id': 'example'}, arguments={'note': 'Changed'}
    )
    with pytest.raises((OSError, EOFError)):
        invoice_vm(result)
