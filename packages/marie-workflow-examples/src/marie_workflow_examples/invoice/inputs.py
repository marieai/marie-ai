"""Build read-only PDF drives for the standalone guest example."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

MAX_BYTES = 8 * 1024 * 1024


def invoice_image(source: Path, digest: str, destination: Path) -> Path:
    """Build a private ext4 input drive containing exactly the admitted PDF."""
    with source.open('rb') as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Invalid invoice size or digest')
    if not data.startswith(b'%PDF-'):
        raise ValueError('Expected a PDF invoice')
    with TemporaryDirectory(dir=destination.parent) as staging:
        Path(staging).chmod(0o755)
        pdf = Path(staging) / 'invoice.pdf'
        pdf.write_bytes(data)
        pdf.chmod(0o444)
        with destination.open('xb') as image:
            destination.chmod(0o600)
            image.truncate(16 * 1024 * 1024)
        subprocess.run(
            ['mkfs.ext4', '-F', '-q', '-d', staging, str(destination)],
            check=True,
            timeout=30,
        )
    return destination
