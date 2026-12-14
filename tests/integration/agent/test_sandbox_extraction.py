"""Exercise staging and OCR disposition against real scheduler fences."""

from __future__ import annotations

import base64
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from marie.executor.agent import sandbox_extraction as extraction
from marie.executor.agent.sandbox_allocation import sandbox_pin, snapshot
from marie.executor.agent.sandbox_contracts import ClaimInput
from marie.executor.agent.sandbox_provider import Observation
from marie.executor.agent.sandbox_recovery import Lifecycle
from tests.integration.scheduler.test_sandbox_allocations import claim
from tests.integration.scheduler.test_sandbox_allocations import db as db
from tests.integration.scheduler.test_sandbox_recovery import FixtureProvider
from tests.unit.plugins.test_sandbox_artifacts import signed as signed


@pytest.mark.parametrize(
    'case',
    ['success', 'not_extractable', 'uncertain', 'changed', 'forged', 'changed_options'],
)
async def test_scheduled_extraction(db, signed, case, monkeypatch):
    pool, store = db
    original, binding, _, response = signed
    c = original.claim_input
    s = store.schema
    payload = {
        'on': binding.route,
        'uri': 's3://test/input.md',
        'asset_sha256': hashlib.sha256(b'synthetic').hexdigest(),
        'op_params': {'parse_mode': 'auto', 'strict_result': True},
    }
    data = {'metadata': payload}
    selector, identity = snapshot(data)
    c = ClaimInput.model_validate({**c.model_dump(), 'input_digest': identity})
    dag = uuid4()
    async with pool.acquire() as tx, tx.transaction():
        await tx.execute(
            f"""INSERT INTO {s}.job(id,dag_id,name,state,run_owner,run_attempt_id,run_lease_expires_at,data,organization_id,sandbox)
            VALUES(%s,%s,'extract','active',%s,%s,now()+interval '1 minute',%s::jsonb,%s,%s::jsonb)""",
            c.job_id,
            dag,
            c.run_owner,
            c.run_attempt_id,
            json.dumps(data),
            c.organization_id,
            json.dumps(sandbox_pin(identity, binding.digest)),
        )
        await tx.execute(
            f"""INSERT INTO {s}.job_attempt(job_id,dag_id,job_name,run_attempt_id,run_owner,scheduler_lease_owner,executor)
            VALUES(%s,%s,'extract',%s,%s,%s,'extract_t')""",
            c.job_id,
            dag,
            c.run_attempt_id,
            c.run_owner,
            c.run_owner,
        )
        assert await store.target(
            tx, c.job_id, c.run_attempt_id, c.run_owner, 0, c.worker_incarnation
        )
    winner = await claim(db, c, binding)
    run = Lifecycle(pool, s)
    calls = []

    class Guest(FixtureProvider):
        async def invoke(self, item, request):
            calls.append('invoke')
            grant = json.loads(request)['grant']
            receipt = response['receipt']
            for field in (
                'organizationId',
                'requestId',
                'attemptId',
                'inputGeneration',
                'outputId',
                'bindingDigest',
                'action',
            ):
                receipt[field] = grant[field]
            if case == 'forged':
                receipt['attemptId'] = str(uuid4())
            if case in ('not_extractable', 'uncertain'):
                response['data'] = ''
                empty = hashlib.sha256(b'').hexdigest()
                receipt.update(
                    length=0,
                    status='not_extractable',
                    digest=empty,
                    outputGeneration=empty,
                    result=dict(
                        schema_version='1.0',
                        outcome='not_extractable',
                        canonical_format='md',
                        reason='synthetic',
                    ),
                )
            return json.dumps(response).encode()

        async def dispose(self, item):
            calls.append('dispose')
            return Observation.UNKNOWN if case == 'uncertain' else Observation.DISPOSED

    def ocr(*args, **kwargs):
        calls.append('ocr')
        return {'status': 'succeeded', 'input_ref': {'ref_id': 'generation'}}

    def read(uri, output, **kwargs):
        return output.write(b'changed' if case == 'changed' else b'synthetic')

    monkeypatch.setenv(
        'MARIE_SANDBOX_PLUGIN_SIGNING_KEY',
        base64.b64encode(Ed25519PrivateKey.generate().private_bytes_raw()).decode(),
    )
    monkeypatch.setattr(extraction.StorageManager, 'read_to_file', read)
    monkeypatch.setattr(extraction, 'supports_ocr_input', lambda *a, **k: True)
    monkeypatch.setattr(extraction, 'get_document_type', lambda _: 'md')
    upload = Mock(return_value=['version'])
    monkeypatch.setattr(extraction, 'write_extraction_metadata', upload)
    executor = SimpleNamespace(
        _attempt_worker=SimpleNamespace(provider=Guest(), lifecycle=run, pool=pool),
        runtime_info={},
        _parse_mode=lambda _: 'auto',
        _extract=ocr,
    )
    docs = [SimpleNamespace(asset_key='s3://test/input.md', pages=[])]
    work = extraction.extract(
        executor, await run.load(winner), docs, {'payload': payload}
    )
    if case == 'changed_options':
        await pool.execute(
            f"""UPDATE {s}.job SET data=jsonb_set(data, '{{metadata,pages}}', '"2"')
                WHERE id=%s""",
            c.job_id,
        )
        with pytest.raises(PermissionError, match='lost authority'):
            await work
        assert not calls and not upload.called
        return
    if case in ('changed', 'forged', 'uncertain'):
        with pytest.raises((ValueError, RuntimeError)):
            await work
        assert 'ocr' not in calls and not upload.called
        assert await pool.fetchval(f'SELECT count(output) FROM {store.schema}.job') == 0
        if case == 'changed':
            assert not calls
        return
    result = await work
    if case == 'success':
        assert upload.called and calls == ['invoke']
        assert c.run_attempt_id.hex in result['input_ref']['ref_id']
    else:
        assert not upload.called and calls == ['invoke', 'dispose', 'ocr']
    async with pool.acquire() as tx, tx.transaction():
        assert await store.commit_result(tx, winner, {'input_ref': result['input_ref']})
