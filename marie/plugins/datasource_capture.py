"""Persist small inline datasource documents before KB admission."""

from __future__ import annotations

import base64
import hashlib
import io
import re
from typing import Any
from uuid import UUID

from marie.storage import StorageManager

_MAX_BYTES = 640 * 1024
_READERS = {
    'ext.shaba.litecrawl',
    'ext.shaba.ndjson',
    'ext.shaba.webdav',
    'ext.langgenius.onedrive_datasource',
    'ext.langgenius.notion_datasource',
    'ext.langgenius.azure_blob_datasource',
    'ext.langgenius.google_cloud_storage',
    'ext.langgenius.github_datasource',
    'ext.langgenius.gitlab_datasource',
    'ext.langgenius.box_datasource',
    'ext.langgenius.dropbox_datasource',
    'ext.langgenius.firecrawl_datasource',
    'ext.langgenius.aws_s3_storage',
    'ext.langgenius.sharepoint_datasource',
    'ext.langgenius.google_drive',
    'ext.langgenius.confluence_datasource',
}


def capture_documents(
    binding: dict[str, Any], records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Convert a bounded document batch to tenant-owned, content-addressed references."""
    if binding['package_ref'] not in _READERS:
        raise ValueError('Unsupported inline document reader')
    tenant, index, source = (
        UUID(str(binding[key])) for key in ('tenant_id', 'index_id', 'source_id')
    )
    prefix = (
        f"s3://{binding['bucket_name']}/tenants/{tenant}/kb-indexes/{index}"
        f"/sources/{source}"
    )
    seen: set[str] = set()
    writes: dict[str, bytes] = {}
    items: list[dict[str, Any]] = []
    size = 0
    for record in records:
        key = record['id']
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError('Missing or duplicate datasource identifier')
        seen.add(key)
        if record.get('deleted') is True:
            items.append({'id': key, 'deleted': True})
            continue
        suffix = record['extension']
        if not re.fullmatch(r'[a-z0-9]{1,12}', suffix):
            raise ValueError('Invalid datasource file extension')
        body = base64.b64decode(record['content_base64'], validate=True)
        size += len(body)
        if size > _MAX_BYTES or not body:
            raise ValueError('Invalid inline datasource size')
        digest = hashlib.sha256(body).hexdigest()
        uri = f'{prefix}/{digest}.{suffix}'
        item: dict[str, Any] = {'id': key, 'uri': uri}
        if suffix in ('md', 'txt'):
            body.decode('utf-8')
            item['input_ref'] = {
                'kind': 'text',
                'uri': uri,
                'media_type': 'text/markdown' if suffix == 'md' else 'text/plain',
                'sha256': digest,
            }
        else:
            if (binding.get('index_metadata') or {}).get(
                'retrievalBackend'
            ) == 'postgresql_text':
                raise ValueError('Text indexes require plain text or Markdown')
            item['sha256'] = digest
        writes[uri] = body
        items.append(item)
    for uri, body in writes.items():
        if not StorageManager.write(io.BytesIO(body), uri, overwrite=True):
            raise OSError('Unable to persist datasource document')
    return items
