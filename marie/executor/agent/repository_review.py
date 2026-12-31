"""Bind a Strands interruption to the scheduler's assigned human review."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from uuid import NAMESPACE_OID, UUID, uuid5

from deploy.marie_sandbox.protocol import MAX_WIRE_BYTES, bounded_text, decode_json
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


def _pending(snapshot: dict, kind: str) -> tuple[str, dict]:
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
        or interrupt['name'] != kind
        or interrupt['id'] != interrupt_id
        or interrupt['response'] is not None
        or not re.fullmatch(r'[\w.:-]{1,256}', ident)
        or interrupt_id != f'v1:before_tool_call:{ident}:{uuid5(NAMESPACE_OID, kind)}'
        or message['role'] != 'assistant'
        or message != data['messages'][-1]
        or len(set(ids)) != len(ids)
        or completed != ids[: len(completed)]
        or not isinstance(call['input'], dict)
    ):
        raise ValueError('Invalid pending tool review')
    return interrupt_id, call


def pending_call(snapshot: dict, grants: list[dict]) -> dict:
    """Bind the sequential executor's interrupt to one reviewable grant."""
    interrupt_id, call = _pending(snapshot, 'marie:tool-review')
    ident = call['toolUseId']
    (grant,) = [
        g for g in grants if g['binding'] == call['name'] and g.get('requireApproval')
    ]
    validate_repository_tool_arguments(
        grant['binding'], call['input'], grant.get('mcp')
    )
    return {
        'interrupt_id': interrupt_id,
        'tool_use_id': ident,
        'tool_id': grant['toolId'],
        'name': grant['binding'],
        'arguments_sha256': _digest(call['input']),
        'arguments': call['input'],
    }


def specialist_call(snapshot: dict, bundle: dict, path: list[str]) -> dict:
    """Resolve the proposed wrapper exclusively among direct children."""
    interrupt_id, call = _pending(snapshot, 'marie:specialist')
    if call['input'].keys() != {'task'}:
        raise ValueError('Expected a specialist task')
    task = bounded_text(call['input']['task'])
    for member in bundle['members']:
        wrapper = 'ask_' + member['path'][-1].replace('-', '')
        if member['path'][:-1] == path and call['name'] == wrapper:
            return {
                'member': member,
                'task': task,
                'call': call['toolUseId'],
                'interruptId': interrupt_id,
            }
    raise PermissionError('Unadmitted specialist')


class ReviewPending(Exception):
    """Stop the monitored execution before closing its lease."""

    def __init__(self, snapshot: dict, review: ToolReview) -> None:
        super().__init__('Tool approval requested')
        self.snapshot = snapshot
        self.review = review


class ToolReview:
    def __init__(
        self,
        item: Allocation,
        grants: list[dict],
        store: SuspensionStore,
        bundle: dict | None = None,
    ) -> None:
        self.item = item
        self.root_grants = grants
        self.board: UUID | None = None
        self.bundle = bundle
        self.visits: list[dict] = []
        self.composition: dict | None = None
        self.approved_visit = ''
        self.store = store
        self.claim = item.claim.claim_input
        self.wait: dict | None = None
        self.call: dict | None = None

    @property
    def member(self) -> dict | None:
        return self.visits[-1]['member'] if self.visits else None

    @property
    def grants(self) -> list[dict]:
        if not self.member:
            return self.root_grants
        return self.member['grants'] + self.member_board_grants

    @property
    def member_board_grants(self) -> list[dict]:
        from marie.executor.agent.repository_board import board_grants

        if self.board and self.member:
            return board_grants(self.member.get('reviewAllTools', False))
        return []

    @property
    def visit_id(self) -> str:
        return self.visits[-1]['id'] if self.visits else ''

    def enter(self, snapshot: dict) -> None:
        if not self.bundle:
            raise PermissionError('Missing specialist bundle')
        path = self.member['path'] if self.member else []
        visit = specialist_call(snapshot, self.bundle, path)
        visit['id'] = str(
            uuid5(
                self.claim.job_id,
                _digest([self.visit_id, visit['member']['path'], visit['call']]),
            )
        )
        visit['snapshot'] = snapshot
        self.visits.append(visit)

    def _identity(self) -> dict:
        if self.member:
            return {
                'agent_id': self.member['agentId'],
                'member_path': self.member['path'],
                'visit_id': self.visit_id,
                'package_digest': self.member['manifestDigest'],
                'input_digest': self.claim.input_digest,
                'binding_digest': self.item.claim.binding_digest,
            }
        return {
            'agent_id': str(self.item.binding.target.agent_id),
            'member_path': [],
            'package_digest': self.item.binding.target.manifest_digest,
            'input_digest': self.claim.input_digest,
            'binding_digest': self.item.claim.binding_digest,
        }

    def restore_member(self) -> None:
        active = self.composition['active']
        (member,) = [
            m for m in self.bundle['members'] if m['path'] == [active['memberId']]
        ]
        self.visits.append({**active, 'member': member})

    def _proposal(self, snapshot: dict) -> dict:
        if 'memberStart' not in snapshot:
            return pending_call(snapshot, self.grants)
        if (
            not self.composition
            or len(self.visits) != 1
            or snapshot != {'memberStart': self.visit_id}
            or not any(
                n['id'] == self.member['path'][0] and n.get('review')
                for n in self.bundle['composition']['nodes']
            )
        ):
            raise PermissionError('Invalid member start decision')
        return {
            'interrupt_id': 'member:' + self.visit_id,
            'tool_use_id': self.visit_id,
            'tool_id': self.member['path'][0],
            'name': 'start_member',
            'arguments_sha256': _digest({}),
            'arguments': {},
        }

    async def suspend(self, snapshot: dict) -> dict:
        """Persist the exact request and emit the existing human approval event."""
        c = self.claim
        call = self._proposal(snapshot)
        checkpoint = _encode(
            {
                'parents': [v['snapshot'] for v in self.visits if 'snapshot' in v],
                **({'composition': self.composition} if self.composition else {}),
                'snapshot': snapshot,
            }
            if self.visits
            else snapshot
        )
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
        if 'memberStart' in snapshot:
            proposal['member_start'] = True
        if self.member:
            proposal.update(
                member_path=self.member['path'],
                specialist=self.member['name'],
                visit_id=self.visit_id,
            )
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
        if self.bundle and 'composition' in self.bundle:
            self.composition = snapshot['composition']
            self.restore_member()
        if 'parents' in snapshot:
            for parent in snapshot['parents']:
                self.enter(parent)
            snapshot = snapshot['snapshot']
        call = self._proposal(snapshot)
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
        self.approved_visit = self.visit_id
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
            or self.approved_visit != self.visit_id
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
