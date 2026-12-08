"""Prepare and publish the exact invoice note presented for approval."""

import hashlib
import json
import re
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5


def _digest(
    tenant: str, workspace: str | None, document: str, revision: int, note: str
) -> str:
    encoded = json.dumps(
        [tenant, workspace, document, revision, note], separators=(',', ':')
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare(
    invoice: dict[str, Any], *, tenant: str, workspace: str | None
) -> dict[str, Any]:
    """Construct a reviewable note from an upstream two-decimal invoice total."""
    tenant = str(UUID(tenant))
    workspace = str(UUID(workspace)) if workspace else None
    document = invoice.get('document_id')
    revision = invoice.get('document_revision')
    number = invoice.get('invoice_number')
    currency = invoice.get('currency')
    amount = invoice.get('total_minor_units')
    if not isinstance(document, str) or not 1 <= len(document) <= 256:
        raise ValueError('Expected an invoice document ID')
    if type(revision) is not int or not 1 <= revision <= 2**31 - 1:
        raise ValueError('Expected a positive document revision')
    if not isinstance(number, str) or not re.fullmatch(
        r'[A-Za-z0-9./_-]{1,64}', number
    ):
        raise ValueError('Expected an invoice number')
    if currency not in ('USD', 'EUR', 'GBP'):
        raise ValueError('Expected USD, EUR or GBP')
    if type(amount) is not int or not 0 <= amount <= 10**14:
        raise ValueError('Expected a nonnegative invoice total in minor units')
    note = f'Invoice {number} totals {currency} {amount // 100}.{amount % 100:02d}.'
    return {
        'tenant_id': tenant,
        'workspace_id': workspace,
        'document_id': document,
        'document_revision': revision,
        'note': note,
        'proposal_sha256': _digest(tenant, workspace, document, revision, note),
    }


def publish(reviewed: dict[str, Any]) -> dict[str, Any]:
    """Return a reproducible publication receipt for one reviewed producer output."""
    job, dag = UUID(reviewed['job_id']), UUID(reviewed['dag_id'])
    tenant, workspace = reviewed['tenant_id'], reviewed['workspace_id']
    document, revision, note = (
        reviewed['document_id'],
        reviewed['document_revision'],
        reviewed['note'],
    )
    digest = _digest(tenant, workspace, document, revision, note)
    if reviewed['proposal_sha256'] != digest:
        raise ValueError('Reviewed proposal digest mismatch')
    return {
        'publication_id': str(uuid5(NAMESPACE_URL, f'marie:invoice-note:{digest}')),
        'source_job_id': str(job),
        'source_dag_id': str(dag),
        'tenant_id': tenant,
        'workspace_id': workspace,
        'document_id': document,
        'document_revision': revision,
        'note': note,
        'proposal_sha256': digest,
    }
