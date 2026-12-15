"""Persist the invoice workload's approval and effects around one sandbox invocation."""

import asyncio
import base64
import hashlib
import os
import stat
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from deploy.marie_sandbox.profiles.invoice.contract import CONTRACT
from deploy.marie_sandbox.protocol import bounded_text
from marie.scheduler.suspension import SuspensionStore, suspension_id_for_attempt
from marie_workflow_examples.invoice import notes
from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint, canonical
from marie_workflow_examples.invoice.inputs import MAX_BYTES


def read_invoice(input_root: Path, params: dict) -> bytes:
    relative = Path(params['input_path'])
    if relative.is_absolute() or not relative.parts or '..' in relative.parts:
        raise ValueError('Invoice input must be relative to the deployment input root')
    directory_fd = os.open(input_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in relative.parts[:-1]:
            child = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            os.close(directory_fd)
            directory_fd = child
        fd = os.open(
            relative.name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=directory_fd,
        )
        with os.fdopen(fd, 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError('Invoice input must be a regular file')
            content = stream.read(MAX_BYTES + 1)
    finally:
        os.close(directory_fd)
    if (
        len(content) > MAX_BYTES
        or hashlib.sha256(content).hexdigest() != params['input_sha256']
    ):
        raise ValueError('Invoice input size or digest differs from the admitted task')
    if not content.startswith(b'%PDF-'):
        raise ValueError('Expected a PDF invoice')
    return content


async def run_invoice(
    submitted_task: str,
    parameters: dict,
    *,
    store: SuspensionStore,
    input_root: Path,
    profile_digest: str,
    invoke: Callable[[dict], Awaitable[dict]],
) -> dict:
    """Run or resume the reviewed tool call under its scheduled job identity."""
    job_id, attempt, owner = (
        parameters[key] for key in ('job_id', 'run_attempt_id', 'run_owner')
    )
    codec = ReviewCheckpoint()
    job, prior = await store.execution(job_id, run_owner=owner, run_attempt_id=attempt)
    params = job['data']['metadata'].get('op_params')
    if (
        not isinstance(params, dict)
        or set(params) - {'model', 'store_response'}
        != {'task', 'workload', *CONTRACT.task_fields}
        or params.get('workload') != 'invoice'
        or params['task'] != submitted_task
        or not isinstance(params['document_id'], str)
        or not params['document_id']
        or type(params['document_revision']) is not int
        or params['document_revision'] < 1
        or not isinstance(params['input_path'], str)
        or not isinstance(params['input_sha256'], str)
        or len(params['input_sha256']) != 64
    ):
        raise ValueError(
            'Invoice parameters differ from the authoritative scheduled task'
        )
    try:
        bytes.fromhex(params['input_sha256'])
    except ValueError:
        raise ValueError('Invalid admitted invoice digest') from None
    organization_id = job['organization_id']
    session_binding = f"{job_id}:{job['session_id']}"
    previous = None
    approved = False
    if prior is not None:
        prior, checkpoint = await store.load(
            prior['id'],
            run_owner=owner,
            run_attempt_id=attempt,
            organization_id=organization_id,
        )
        pending = prior['interrupt']
        if (
            prior['reason'] != 'human_approval'
            or pending.get('input_sha256') != params['input_sha256']
            or pending.get('profile_digest') != profile_digest
            or prior['proposal'].get('document_id') != params['document_id']
            or prior['proposal'].get('document_revision') != params['document_revision']
            or prior['resume_event'].get('data', {}).get('decision')
            not in ('approve', 'reject')
        ):
            raise ValueError(
                'Continuation conflicts with its reviewed input or profile'
            )
        binding = (
            pending['checkpoint_digest'],
            pending['interrupt_id'],
            pending['tool_use_id'],
            pending['arguments']['note'],
        )
        previous = codec.restore(
            checkpoint,
            organization_id,
            session_binding,
            params['input_sha256'],
            profile_digest,
            suspension_id=prior['id'],
            binding=binding,
        )
        approved = prior['resume_event']['data']['decision'] == 'approve'
    effects = await notes.published_notes(store.pool, job_id, job['session_id'])

    current_effect = None
    if prior is None:
        document = await asyncio.to_thread(read_invoice, input_root, params)
        payload = {'pdf': base64.b64encode(document).decode('ascii')}
    else:
        pending = prior['interrupt']
        if approved:
            current_effect = notes.approved_receipt(
                prior, pending['tool_use_id'], pending['arguments']['note']
            )
        payload = {
            'snapshot': previous,
            'approved': approved,
            'receipt': current_effect,
            **{
                key: pending[key]
                for key in ('interrupt_id', 'tool_use_id', 'name', 'arguments')
            },
        }
    outcome = await invoke(payload)
    if not isinstance(outcome, dict):
        raise ValueError('Invalid invoice workload result')
    consumed = outcome.pop('published_call', None)
    if consumed != (prior['interrupt']['tool_use_id'] if approved else None):
        raise ValueError('Invoice result differs from the reviewed tool call')
    if current_effect:
        saved = await notes.publish_note(
            store,
            prior['id'],
            run_owner=owner,
            run_attempt_id=attempt,
            organization_id=organization_id,
            tool_use_id=consumed,
            note=prior['interrupt']['arguments']['note'],
        )
        if saved != current_effect:
            raise ValueError(
                'Invoice publication receipt differs from the reviewed effect'
            )
        if saved not in effects:
            effects.append(saved)
    if set(outcome) == {'text'}:
        return {
            'job_output': {'text': bounded_text(outcome['text']), 'effects': effects}
        }
    snapshot = outcome['snapshot']
    proposal = codec.freeze(
        snapshot,
        organization_id=organization_id,
        job=session_binding,
        input_digest=params['input_sha256'],
        profile=profile_digest,
        suspension_id=suspension_id_for_attempt(attempt),
        previous_snapshot=previous,
    )
    if (
        outcome['interrupt_id'],
        outcome['tool_use_id'],
        outcome['name'],
        outcome['arguments'],
    ) != (
        proposal.interrupt_id,
        proposal.tool_use_id,
        'publish_invoice_note',
        {'note': proposal.note},
    ):
        raise ValueError('Suspended guest call differs from its checkpoint')
    if previous is not None:
        result = snapshot['data']['messages'][len(previous['data']['messages'])][
            'content'
        ][0]['toolResult']
        if approved and (
            current_effect is None
            or result['status'] != 'success'
            or result['content'] != [{'text': canonical(current_effect).decode()}]
        ):
            raise ValueError(
                'Checkpoint omitted or changed the committed effect receipt'
            )
        if not approved and result['status'] != 'error':
            raise ValueError(
                'Denied tool call cannot produce a successful checkpoint result'
            )

    wait = await store.suspend(
        job_id=job_id,
        run_owner=owner,
        run_attempt_id=attempt,
        reason='human_approval',
        checkpoint=proposal.checkpoint,
        wait_pattern={
            'source': [f'urn:marie:review:{organization_id}'],
            'type': ['ai.marie.review.completed.v1'],
        },
        interrupt={
            'tool_use_id': proposal.tool_use_id,
            'name': 'publish_invoice_note',
            'arguments': {'note': proposal.note},
            'interrupt_id': proposal.interrupt_id,
            'checkpoint_digest': proposal.checkpoint_digest,
            'input_sha256': params['input_sha256'],
            'profile_digest': profile_digest,
        },
        proposal={
            'document_id': params['document_id'],
            'document_revision': params['document_revision'],
            'note': proposal.note,
            'proposal_sha256': proposal.proposal_digest,
        },
        expires_at=datetime.now(timezone.utc) + timedelta(days=1),
    )
    return {'job_suspension': {'id': wait['id']}}
