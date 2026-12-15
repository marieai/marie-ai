"""Host and wire contract for the reviewed invoice example."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ...workload_contract import WorkloadContract

if TYPE_CHECKING:
    from marie.scheduler.suspension import SuspensionStore


def _validate(provider: str, schema: str, root: Path | None) -> None:
    if (
        provider != 'self_hosted'
        or schema != 'marie_scheduler'
        or root is None
        or not root.is_absolute()
    ):
        raise ValueError(
            'Invoice review requires a self-hosted release, an absolute input root and the scheduler database'
        )


def _normalize_task(op: dict) -> dict:
    # Protobuf Struct represents JSON integers as doubles on the worker.
    revision = op['document_revision']
    if (
        type(revision) not in (int, float)
        or not 1 <= revision < 2**53
        or revision != int(revision)
    ):
        raise ValueError('Expected an exact positive invoice revision')
    return {**op, 'document_revision': int(revision)}


async def _review(
    submitted_task: str,
    parameters: dict,
    *,
    store: SuspensionStore,
    input_root: Path,
    profile_digest: str,
    invoke: Callable[[dict], Awaitable[dict]],
) -> dict:
    # The guest also reads the contract, but only the host loads the review adapter.
    from marie_workflow_examples.invoice.workload import run_invoice

    return await run_invoice(
        submitted_task,
        parameters,
        store=store,
        input_root=input_root,
        profile_digest=profile_digest,
        invoke=invoke,
    )


CONTRACT = WorkloadContract(
    model=True,
    required_output='json',
    max_input_bytes=12 * 1024 * 1024,
    payload_field='invoice',
    task_fields=frozenset(
        {'document_id', 'document_revision', 'input_path', 'input_sha256'}
    ),
    normalize_task=_normalize_task,
    validate_deployment=_validate,
    run_review=_review,
    input_root_setting='invoice_input_root',
)
