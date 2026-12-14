"""Sign document requests and bind responses to the admitted worker claim."""

from __future__ import annotations

import base64
import hashlib
import os
import time
from uuid import uuid4

from deploy.marie_sandbox.plugin_handler import decode_object, wire_limit
from marie.executor.agent.sandbox_contracts import Binding, Claim, PluginProgram
from marie.plugin_daemon.envelope import sign_attempt_grant
from marie.plugins.sandbox_artifacts import (
    PluginGrant,
    PluginReceipt,
    PluginRequest,
    StagedResult,
    validate_receipt,
)


def _context(claim: Claim, binding: Binding) -> dict:
    if (
        not isinstance(binding.target, PluginProgram)
        or Claim.bind(claim.claim_input, binding) != claim
    ):
        raise ValueError('Invalid plugin attempt')
    return dict(
        organizationId=str(binding.organization_id),
        attemptId=str(claim.handle.attempt_id),
        workerIncarnation=str(claim.claim_input.worker_incarnation),
        claimDigest=claim.claim_input.input_digest,
        bindingDigest=binding.digest,
        audience=binding.image_digest,
        packages=binding.target.packages,
        action=binding.target.entry,
        maxInputBytes=binding.max_input_bytes,
        maxOutputBytes=binding.max_output_bytes,
    )


def build_plugin_request(
    claim: Claim,
    binding: Binding,
    document: bytes,
    *,
    file_type: str,
    expires_at: float,
    signing_key: bytes | None = None,
) -> bytes:
    """Authorize one content-addressed document under the active deployment."""
    context = _context(claim, binding)
    if (
        not document
        or len(document) > binding.max_input_bytes
        or expires_at <= time.time()
    ):
        raise ValueError('Invalid document size or expired attempt')
    digest = hashlib.sha256(document).hexdigest()
    request_id = str(uuid4())
    grant = PluginGrant(
        **context,
        version='plugin_request_v1',
        requestId=request_id,
        outputId=f'{binding.organization_id}/{claim.handle.attempt_id}/{request_id}',
        inputGeneration=digest,
        inputDigest=digest,
        fileType=file_type.lower(),
        expiresAt=int(min(expires_at, time.time() + binding.timeout_seconds) * 1000),
    )
    if signing_key is None:
        signing_key = base64.b64decode(
            os.environ['MARIE_SANDBOX_PLUGIN_SIGNING_KEY'], validate=True
        )
    return (
        PluginRequest(
            grant=grant,
            signature=sign_attempt_grant(grant.model_dump(mode='json'), signing_key),
            document=base64.b64encode(document).decode(),
        )
        .model_dump_json()
        .encode()
    )


def validate_plugin_response(
    claim: Claim, binding: Binding, request: bytes, response: bytes
) -> StagedResult:
    """Use the locally retained signed request and the original scheduler claim."""
    context = _context(claim, binding)
    grant = PluginRequest.model_validate_json(request).grant
    if any(getattr(grant, k) != v for k, v in context.items()):
        raise ValueError('Plugin request does not match attempt')
    message = decode_object(response, wire_limit(binding.max_output_bytes))
    if message.keys() != {'receipt', 'data'} or not isinstance(message['data'], str):
        raise ValueError('Expected one terminal plugin receipt')
    receipt = PluginReceipt.model_validate(message['receipt'], strict=True)
    if receipt.length > binding.max_output_bytes or len(message['data']) != 4 * (
        (receipt.length + 2) // 3
    ):
        raise ValueError('Plugin result length does not match receipt')
    return validate_receipt(
        grant, receipt, [base64.b64decode(message['data'], validate=True)]
    )
