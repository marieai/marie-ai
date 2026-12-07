"""Capture and restage immutable inputs for the invoice pilot."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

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


class InvoiceInputs:
    """Versioned S3 input storage for a single-tenant worker pool."""

    def __init__(self, client: Any, bucket: str, tenant: str, namespace: str) -> None:
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', tenant):
            raise ValueError('Invalid deployment tenant')
        self.client, self.bucket, self.tenant = client, bucket, tenant
        self.namespace = str(UUID(namespace))
        self.prefix = f'invoice-inputs/{self.namespace}/{tenant}/'

    def _key(self, digest: str) -> str:
        if not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('Invalid invoice digest')
        return f'{self.prefix}{digest}.pdf'

    def capture(self, path: Path) -> tuple[str, str, int]:
        with path.open('rb') as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or not data.startswith(b'%PDF-'):
            raise ValueError('Expected a bounded PDF')
        digest = hashlib.sha256(data).hexdigest()
        if (
            self.client.get_bucket_versioning(Bucket=self.bucket).get('Status')
            != 'Enabled'
        ):
            raise ValueError('Invoice input bucket requires versioning')
        result = self.client.put_object(
            Bucket=self.bucket,
            Key=self._key(digest),
            Body=data,
            ServerSideEncryption='AES256',
            ContentType='application/pdf',
        )
        version = result.get('VersionId')
        if not version or version == 'null':
            raise ValueError('Invoice upload did not return an immutable version')
        return version, digest, len(data)

    def stage(self, claim: dict, directory: Path) -> Path:
        if claim['tenant_id'] != self.tenant:
            raise ValueError('Unexpected invoice tenant')
        digest, version = claim['input_digest'], claim['input_version']
        if not version or version == 'null':
            raise ValueError('Missing immutable invoice version')
        obj = self.client.get_object(
            Bucket=self.bucket, Key=self._key(digest), VersionId=version
        )
        stream = obj['Body']
        try:
            if (
                obj.get('VersionId') != version
                or obj['ContentLength'] != claim['input_bytes']
                or obj['ContentLength'] > MAX_BYTES
            ):
                raise ValueError('Invalid immutable invoice metadata')
            data = stream.read(MAX_BYTES + 1)
        finally:
            stream.close()
        if len(data) != claim['input_bytes']:
            raise ValueError('Truncated invoice version')
        source = directory / 'source.pdf'
        source.write_bytes(data)
        return invoice_image(source, digest, directory / 'input.ext4')
