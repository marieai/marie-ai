"""Worker-side artifact validation before scheduler-fenced publication."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from marie.extraction.artifacts import MAX_ARTIFACT_BYTES, SUPPORTED_MEDIA_TYPES
from marie.extraction.models import (
    CapabilitySnapshot,
    ExtractionResult,
    ExtractionSuccess,
)
from pydantic import BaseModel, ConfigDict, Field

from deploy.marie_sandbox import plugin_handler
from marie.executor.agent.sandbox_contracts import (
    AttemptDeployment,
    Digest,
    PackageGrant,
    PluginProgram,
)


class _WireModel(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, hide_input_in_errors=True)


class _Correlation(_WireModel):
    organizationId: str
    attemptId: str
    requestId: str
    bindingDigest: Digest
    action: plugin_handler.Action
    inputGeneration: Digest
    outputId: str


class PluginGrant(_Correlation):
    version: Literal['plugin_request_v1']
    workerIncarnation: str
    audience: str
    claimDigest: Digest
    inputDigest: Digest
    fileType: str = Field(pattern=r'^[a-z0-9][a-z0-9_+-]{0,63}$')
    maxInputBytes: int = Field(strict=True, gt=0)
    maxOutputBytes: int = Field(strict=True, gt=0)
    expiresAt: int = Field(strict=True, gt=0)
    packages: tuple[PackageGrant, ...]


class PluginRequest(_WireModel):
    grant: PluginGrant
    signature: str
    document: str


class PluginReceipt(_Correlation):
    version: Literal['plugin_receipt_v1']
    status: Literal['success', 'not_extractable']
    outputGeneration: Digest
    length: int = Field(strict=True, ge=0)
    digest: Digest
    result: ExtractionResult
    capabilities: CapabilitySnapshot


@dataclass(frozen=True)
class StagedResult:
    result: ExtractionResult
    content: str
    capabilities: dict
    data: bytes


def check_plugin_metadata(plugins: list[dict], deployment: AttemptDeployment) -> None:
    """Check deployment-owned binary_child declarations without host discovery."""
    declared = {}
    for item in plugins or []:
        if (
            not isinstance(item, dict)
            or not item.get('package')
            or item['package'] in declared
            or item.get('discovery', 'binary_child') != 'binary_child'
            or set(item)
            - {'package', 'path', 'actions', 'timeout_s', 'discovery', 'policy'}
        ):
            raise ValueError('Invalid guest plugin declaration')
        declared[item['package']] = item
    grants = {
        g.package: g
        for target in deployment.bindings
        if isinstance(target, PluginProgram)
        for g in target.packages
    }
    if not grants or declared.keys() != grants.keys():
        raise ValueError('Guest packages do not match deployment')
    for name, grant in grants.items():
        actions = declared[name].get('actions')
        if declared[name].get('policy', grant.policy) != grant.policy:
            raise ValueError('Guest policy does not match deployment')
        if not isinstance(actions, list) or sorted(actions) != sorted(grant.actions):
            raise ValueError('Guest actions do not match deployment')
        required = (
            {'capabilities', plugin_handler.ACTION}
            if name == plugin_handler.PACKAGE
            else {'validate'}
        )
        if not required.issubset(grant.actions):
            raise ValueError('Missing required guest plugin action')


def validate_receipt(
    claim: PluginGrant, receipt: PluginReceipt, stream: Iterable[bytes]
) -> StagedResult:
    """Stage exactly one authorized artifact in memory. Persistence is a separate fence."""
    if (
        any(getattr(receipt, k) != getattr(claim, k) for k in _Correlation.model_fields)
        or receipt.outputGeneration != receipt.digest
        or receipt.length > min(claim.maxOutputBytes, MAX_ARTIFACT_BYTES)
        or receipt.status != receipt.result.outcome
        or not receipt.capabilities.ready
        or time.time() * 1000 >= claim.expiresAt
    ):
        raise ValueError('Uncorrelated or expired plugin result')
    result = receipt.result
    if isinstance(result, ExtractionSuccess):
        artifact = result.artifact
        page_count = result.metadata.get('page_count', 1)
        supported = any(
            cap.canonical_format == result.provenance.canonical_format
            and 'semantic' in cap.intents
            and result.result_kind in cap.result_kinds
            and result.provenance.provider in cap.providers
            for cap in receipt.capabilities.formats
        )
        if (
            not supported
            or artifact.path != 'document'
            or artifact.media_type not in SUPPORTED_MEDIA_TYPES
            or artifact.size_bytes != receipt.length
            or artifact.sha256 != receipt.digest
            or type(page_count) is not int
            or not 0 <= page_count <= 10000
        ):
            raise ValueError('Invalid extraction descriptor')
    elif (
        receipt.length
        or not result.reason.strip()
        or not result.canonical_format.strip()
    ):
        raise ValueError('Invalid fallback disposition')
    body = bytearray()
    for chunk in stream:
        if time.time() * 1000 >= claim.expiresAt:
            raise ValueError('Expired plugin artifact stream')
        if not isinstance(chunk, bytes) or len(chunk) > receipt.length - len(body):
            raise ValueError('Oversized extraction stream')
        body.extend(chunk)
    if (
        len(body) != receipt.length
        or hashlib.sha256(body).hexdigest() != receipt.digest
        or time.time() * 1000 >= claim.expiresAt
        or body.count(b'\f') > 10000
    ):
        raise ValueError('Invalid or expired extraction artifact')
    return StagedResult(
        result, body.decode('utf-8'), receipt.capabilities.model_dump(), bytes(body)
    )
