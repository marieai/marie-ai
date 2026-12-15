"""Bind a Strands interruption to the scheduler's assigned human review."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from uuid import NAMESPACE_OID, uuid5

from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES, decode_json
from marie.executor.agent.repository_tools import validate_repository_tool_arguments
from marie.executor.agent.sandbox_provider import Allocation
from marie.scheduler.suspension import SuspensionStore, suspension_id_for_attempt
from marie.storage.database.postgres_pool import AsyncPostgresConnection


def _encode(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def _digest(value: object) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def pending_call(snapshot: dict, grants: list[dict]) -> dict:
    """Identify the first incomplete call of the sequential tool executor."""
    data = snapshot['data']
    state = data['interrupt_state']
    (interrupt_id,) = state['interrupts']
    interrupt = state['interrupts'][interrupt_id]
    pending = state['pending_tool_execution']
    message = pending['assistant_message']
    calls = [b['toolUse'] for b in message['content'] if 'toolUse' in b]
    completed = [r['toolUseId'] for r in pending['completed_tool_results']]
    ids = [c['toolUseId'] for c in calls]
    call = calls[len(completed)]
    ident = call['toolUseId']
    if (
        snapshot['scope'] != 'agent'
        or snapshot['schema_version'] != '1.0'
        or state['activated'] is not True
        or interrupt['name'] != 'marie:tool-review'
        or interrupt['id'] != interrupt_id
        or interrupt['response'] is not None
        or not re.fullmatch(r'[\w.:-]{1,256}', ident)
        or interrupt_id
        != f'v1:before_tool_call:{ident}:{uuid5(NAMESPACE_OID, "marie:tool-review")}'
        or message['role'] != 'assistant'
        or message != data['messages'][-1]
        or len(set(ids)) != len(ids)
        or completed != ids[: len(completed)]
        or not isinstance(call['input'], dict)
    ):
        raise ValueError('Invalid pending tool review')
    (grant,) = [
        g for g in grants if g['binding'] == call['name'] and g.get('requireApproval')
    ]
    validate_repository_tool_arguments(grant['binding'], call['input'])
    return {
        'interrupt_id': interrupt_id,
        'tool_use_id': ident,
        'tool_id': grant['toolId'],
        'name': grant['binding'],
        'arguments_sha256': _digest(call['input']),
        'arguments': call['input'],
    }


class ReviewPending(Exception):
    """Stop the monitored execution before closing its lease."""

    def __init__(self, snapshot: dict, review: ToolReview) -> None:
        super().__init__('Tool approval requested')
        self.snapshot = snapshot
        self.review = review


class ToolReview:
    def __init__(
        self, item: Allocation, grants: list[dict], store: SuspensionStore
    ) -> None:
        self.item = item
        self.grants = grants
        self.store = store
        self.claim = item.claim.claim_input
        self.wait: dict | None = None
        self.call: dict | None = None

    def _identity(self) -> dict:
        return {
            'agent_id': str(self.item.binding.target.agent_id),
            'member_path': [],
            'package_digest': self.item.binding.target.manifest_digest,
            'input_digest': self.claim.input_digest,
            'binding_digest': self.item.claim.binding_digest,
        }

    async def suspend(self, snapshot: dict) -> dict:
        """Persist the exact request and emit the existing human approval event."""
        c = self.claim
        call = pending_call(snapshot, self.grants)
        checkpoint = _encode(snapshot)
        # Leave room for the task, session and descriptors in the continuation.
        if len(checkpoint) > MAX_WIRE_BYTES // 2:
            raise ValueError('Review snapshot exceeds the continuation budget')
        ident = suspension_id_for_attempt(str(c.run_attempt_id))
        evidence = {
            **self._identity(),
            **call,
            'checkpoint_digest': hashlib.sha256(checkpoint).hexdigest(),
        }
        proposal = {
            'kind': 'agent_tool',
            'agent_id': evidence['agent_id'],
            'tool': call['name'],
            'tool_use_id': call['tool_use_id'],
            'arguments': call['arguments'],
            'arguments_sha256': call['arguments_sha256'],
            'proposal_sha256': _digest(evidence),
        }
        wait = await self.store.suspend(
            job_id=str(c.job_id),
            run_owner=c.run_owner,
            run_attempt_id=str(c.run_attempt_id),
            reason='human_approval',
            checkpoint=checkpoint,
            wait_pattern={
                'source': [f'urn:marie:review:{c.organization_id}'],
                'type': ['ai.marie.review.completed.v1'],
                'data': {'suspension_id': [ident]},
            },
            interrupt=evidence,
            proposal=proposal,
            expires_at=datetime.now(timezone.utc) + timedelta(days=1),
        )
        return {'job_suspension': {'id': wait['id']}}

    async def continuation(self) -> dict | None:
        """Only restore a decision belonging to this leased job and package."""
        c = self.claim
        _, prior = await self.store.execution(
            str(c.job_id), run_owner=c.run_owner, run_attempt_id=str(c.run_attempt_id)
        )
        if prior is None:
            return None
        record, raw = await self.store.load(
            prior['id'],
            organization_id=str(c.organization_id),
            run_owner=c.run_owner,
            run_attempt_id=str(c.run_attempt_id),
        )
        snapshot = decode_json(raw)
        call = pending_call(snapshot, self.grants)
        evidence = {
            **self._identity(),
            **call,
            'checkpoint_digest': hashlib.sha256(raw).hexdigest(),
        }
        event = record['resume_event']
        decision = event['data']['decision']
        if (
            record['reason'] != 'human_approval'
            or record['job_id'] != str(c.job_id)
            or record['interrupt'] != evidence
            or record['proposal']['proposal_sha256'] != _digest(evidence)
            or event['source'] != f'urn:marie:review:{c.organization_id}'
            or event['type'] != 'ai.marie.review.completed.v1'
            or event['data']['suspension_id'] != record['id']
            or decision not in ('approve', 'reject')
        ):
            raise PermissionError('Review does not match this tool continuation')
        self.wait, self.call = record, call
        return {
            'snapshot': snapshot,
            'interruptId': call['interrupt_id'],
            'approved': decision == 'approve',
        }

    async def consume(
        self, tx: AsyncPostgresConnection, call_id: str, identity: str, arguments: dict
    ) -> None:
        """Spend one approved decision under the live job and tool locks."""
        wait, call = self.wait, self.call
        if (
            not wait
            or not call
            or wait['resume_event']['data']['decision'] != 'approve'
            or call_id != call['tool_use_id']
            or identity != call['tool_id']
            or _digest(arguments) != call['arguments_sha256']
        ):
            raise PermissionError('Tool call requires an exact approved proposal')
        spent = await tx.fetchval(
            """UPDATE marie_scheduler.job_suspension AS s
               SET interrupt=jsonb_set(interrupt,'{dispatch_attempt}',to_jsonb(%s::text))
               FROM marie_scheduler.job j
               WHERE s.id=%s AND j.id=s.job_id AND j.current_suspension_id=s.id
                 AND j.run_attempt_id=%s AND s.state='resumed' AND NOT s.interrupt ? 'dispatch_attempt'
                 AND s.expires_at>clock_timestamp() AND s.resume_event#>>'{data,decision}'='approve'
                 AND s.proposal->>'proposal_sha256'=%s
                 AND EXISTS (SELECT FROM marie_scheduler.event_review_decision(%s::uuid) d
                    WHERE d->>'decision'='approve' AND d->>'organization_id'=s.organization_id::text
                      AND d#>>'{data,suspension_id}'=s.id::text
                      AND d#>>'{data,proposal_sha256}'=s.proposal->>'proposal_sha256')
               RETURNING true""",
            str(self.claim.run_attempt_id),
            wait['id'],
            self.claim.run_attempt_id,
            wait['proposal']['proposal_sha256'],
            wait['resume_event']['id'],
        )
        if not spent:
            raise PermissionError('Tool approval unavailable or already consumed')
