import base64

import pytest

from tests.integration.agent.firecracker.test_kvm import invoice_vm as invoice_vm


def test_guest_rejects_pdf_without_text_before_model_request(tmp_path, invoice_vm):
    from reportlab.pdfgen.canvas import Canvas

    source = tmp_path / 'scan.pdf'
    pdf = Canvas(str(source))
    pdf.showPage()
    pdf.save()
    with pytest.raises((OSError, EOFError)):
        invoice_vm({'pdf': base64.b64encode(source.read_bytes()).decode()})
