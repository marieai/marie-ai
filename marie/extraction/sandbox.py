"""Bounded host staging for scheduled document extraction."""

from __future__ import annotations

import asyncio
import hashlib
import io
import re
import tempfile
from pathlib import Path
from typing import Any

from marie.api import value_from_payload_or_args
from marie.executor.agent.sandbox_artifacts import (
    build_plugin_request,
    validate_plugin_response,
)
from marie.extraction.artifacts import saved_extraction_reference
from marie.storage import StorageManager
from marie.utils.docs import get_document_type, supports_ocr_input

from marie.executor.agent.sandbox_provider import Allocation
from marie.extraction import (
    NotExtractable,
    build_extraction_metadata,
    write_extraction_metadata,
)


class _Document(io.BytesIO):
    def __init__(self, limit: int):
        super().__init__()
        self.limit = limit

    def write(self, chunk: bytes) -> int:
        if self.tell() + len(chunk) > self.limit:
            raise ValueError('Document exceeds sandbox limit')
        return super().write(chunk)


def _read(uri: str, expected: str, limit: int) -> bytes:
    if not uri.startswith('s3://') or '?' in uri:
        raise ValueError('Expected a scheduled S3 asset')
    with _Document(limit) as output:
        if not StorageManager.read_to_file(uri, output, overwrite=True, retries=1):
            raise ValueError('Could not stage sandbox asset')
        data = output.getvalue()
    if not data or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Sandbox input changed')
    return data


async def extract(executor: Any, item: Allocation, docs: Any, params: dict) -> dict:
    """Only run OCR for an explicit request or a validated fallback disposition."""
    worker = executor._attempt_worker
    lifecycle = worker.lifecycle
    claim = item.claim
    c = claim.claim_input
    (doc,) = docs
    payload = await lifecycle.check(claim)
    if payload.get('uri', payload.get('srcUrl')) != doc.asset_key:
        raise PermissionError('Unapproved asset location')
    pages = value_from_payload_or_args(payload, 'pages', default='')
    if list(doc.pages or []) != ([int(p) for p in pages.split(',')] if pages else []):
        raise PermissionError('Page selection changed')
    if any(
        params.get(k, payload.get(k)) != payload.get(k)
        for k in ('parse_mode', 'run_params')
    ):
        raise PermissionError('Unapproved parse mode')
    params = {
        key: params[key]
        for key in ('job_id', 'dag_id', 'node_task_id')
        if key in params
    }
    params.update(
        payload=payload,
        run_params=payload.get('run_params') or {},
        queue_id=value_from_payload_or_args(
            payload, 'queue_id', default='0000-0000-0000-0000'
        ),
    )
    if 'parse_mode' in payload:
        params['parse_mode'] = payload['parse_mode']
    data = await asyncio.to_thread(
        _read, doc.asset_key, payload['asset_sha256'], item.binding.max_input_bytes
    )
    suffix = Path(doc.asset_key).suffix.lower()
    if not re.fullmatch(r'\.[a-z0-9]{1,16}', suffix):
        suffix = ''
    # Every storage key is an immutable attempt generation. Only the winner's
    # input_ref is published to downstream DAG nodes.
    ref_id = f'{c.organization_id.hex}-{c.job_id.hex}-{c.run_attempt_id.hex}{suffix}'
    ref_type = 'extract'
    with tempfile.TemporaryDirectory(prefix='marie-verified-') as root:
        local = Path(root) / ('source' + suffix)
        local.write_bytes(data)
        kind = get_document_type(str(local))
        mode = executor._parse_mode(params)
        if mode != 'ocr':
            request = build_plugin_request(
                claim,
                item.binding,
                data,
                file_type=kind,
                expires_at=item.deadline.timestamp(),
            )
            response = await lifecycle.run_claimed(item, worker.provider, request)
            staged = validate_plugin_response(claim, item.binding, request, response)
            if not isinstance(staged.result, NotExtractable):
                metadata = build_extraction_metadata(staged.content, staged.result)
                path = Path(root) / 'document'
                path.write_bytes(staged.data)
                await lifecycle.check(claim)
                uris = await asyncio.to_thread(
                    write_extraction_metadata,
                    ref_id,
                    ref_type,
                    metadata,
                    artifact_path=str(path),
                )
                reference = saved_extraction_reference(ref_id, ref_type, metadata)
                metadata['_stored_asset_uris'] = uris
                return {
                    'status': 'succeeded',
                    'runtime_info': executor.runtime_info,
                    'metadata': metadata,
                    'input_ref': reference,
                }
            async with worker.pool.acquire() as tx, tx.transaction():
                if not await lifecycle.store.revalidate(
                    tx, claim
                ) or not await tx.fetchval(
                    f"""
                    UPDATE {lifecycle.s}.execution_resource SET plugin_disposition='not_extractable',version=version+1
                    WHERE run_attempt_id=%s AND phase='running' AND plugin_disposition IS NULL RETURNING true""",
                    c.run_attempt_id,
                ):
                    raise PermissionError('Stale OCR fallback')
            if not await lifecycle.cleanup(
                c.run_attempt_id, worker=claim, provider=worker.provider, fallback=True
            ):
                raise RuntimeError('OCR requires confirmed guest disposal')
        else:
            async with worker.pool.acquire() as tx, tx.transaction():
                if not await lifecycle.store.revalidate(
                    tx, claim
                ) or not await tx.fetchval(
                    f"""
                    UPDATE {lifecycle.s}.execution_resource SET phase='running',plugin_disposition='ocr_requested',cleanup='confirmed',version=version+1
                    WHERE run_attempt_id=%s AND phase='intent' RETURNING true""",
                    c.run_attempt_id,
                ):
                    raise PermissionError('Stale OCR dispatch')
        if not supports_ocr_input(str(local), format_hint=kind):
            raise ValueError('Document is not OCR-loadable')
        await lifecycle.check(claim)
        trusted = {
            **params,
            'ref_id': ref_id,
            'ref_type': ref_type,
            'payload': {
                **payload,
                'ref_id': ref_id,
                'ref_type': ref_type,
                'return_ocr': True,
            },
        }
        result = await asyncio.to_thread(
            executor._extract, docs, trusted, verified=(str(local), kind)
        )
        if result.get('status') != 'succeeded':
            raise RuntimeError('Scheduled OCR failed')
        return result
