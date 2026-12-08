from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

pytest.importorskip('marie_workflow_examples')


def test_guest_rejects_pdf_without_text_before_model_request(tmp_path: Path) -> None:
    from marie_workflow_examples.invoice.inputs import invoice_image
    from reportlab.pdfgen.canvas import Canvas

    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.transport import Channel

    location = os.getenv('MARIE_INVOICE_FIRECRACKER_ASSETS')
    if not location:
        pytest.skip('build the KVM profile and set MARIE_INVOICE_FIRECRACKER_ASSETS')
    assets = Path(location)
    source = tmp_path / 'scan.pdf'
    pdf = Canvas(str(source))
    pdf.showPage()
    pdf.save()
    drive = invoice_image(
        source,
        hashlib.sha256(source.read_bytes()).hexdigest(),
        tmp_path / 'invoice.ext4',
    )
    runner = FirecrackerRunner(
        assets / 'firecracker', assets / 'kernel', assets / 'rootfs', tmp_path
    )
    with runner.open(35, input_image=drive) as conn:
        channel = Channel(conn)
        assert channel.receive()[0] == 'ready'
        channel.send(
            'start', 'turn', {'durable': True, 'task': 'Review.', 'model': 'aimock'}
        )
        assert channel.receive() == ('error', 'turn', {'code': 'guest_turn_failed'})
