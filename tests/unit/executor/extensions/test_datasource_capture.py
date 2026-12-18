from __future__ import annotations

import base64
import hashlib
from typing import Any
from uuid import uuid4

import pytest

from marie.kb.datasource import datasource_items
from marie.plugins.datasource_capture import capture_documents
from marie.storage import StorageManager


@pytest.fixture
def binding() -> dict[str, Any]:
    return dict(
        package_ref='ext.langgenius.aws_s3_storage',
        tenant_id=uuid4(),
        index_id=uuid4(),
        source_id=uuid4(),
        bucket_name='saved',
        index_metadata={},
    )


def test_capture(binding: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    saved = {}
    monkeypatch.setattr(
        StorageManager,
        'write',
        lambda f, uri, overwrite: saved.setdefault(uri, f.read()),
    )
    record = {
        'id': '../remote.pdf',
        'content_base64': base64.b64encode(b'abc').decode(),
        'extension': 'pdf',
    }
    records = [
        record,
        dict(record, id='page', extension='md'),
        {'id': 'old', 'deleted': True},
    ]
    result = datasource_items(capture_documents(binding, records))
    digest = hashlib.sha256(b'abc').hexdigest()
    prefix = f"s3://saved/tenants/{binding['tenant_id']}/kb-indexes/{binding['index_id']}/sources/{binding['source_id']}/"
    assert saved == {prefix + digest + '.pdf': b'abc', prefix + digest + '.md': b'abc'}
    assert result[0]['sha256'] == digest
    assert result[1]['input_ref']['media_type'] == 'text/markdown'
    assert result[2] == records[2]
    assert datasource_items(capture_documents(binding, records)) == result


def test_invalid_batch_writes_nothing(
    binding: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        StorageManager, 'write', lambda *a, **kw: pytest.fail('unexpected write')
    )
    doc = {'id': 'x', 'extension': 'txt', 'content_base64': 'YQ=='}
    with pytest.raises(ValueError, match='Unsupported inline document reader'):
        capture_documents(dict(binding, package_ref='ext.other'), [doc])
    for bad in (
        doc,
        dict(doc, id='y', extension='../'),
        dict(doc, id='y', content_base64='!'),
        dict(doc, id='y', content_base64='A' * 900000),
    ):
        with pytest.raises(ValueError):
            capture_documents(binding, [doc, bad])
