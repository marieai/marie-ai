"""Persist a completed agent turn alongside the winning scheduled job."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID

from psycopg.types.json import Jsonb

from deploy.marie_sandbox.protocol import bounded_text
from deploy.marie_sandbox.tool_contract import MAX_TOOL_CALLS
from marie.executor.agent.sandbox_contracts import Claim
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)

CHECKPOINT_LIMIT = 48 * 1024
SNAPSHOT_HEADER = {'scope': 'agent', 'schema_version': '1.0'}


def _encode(value: object) -> bytes:
    return json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(',', ':')
    ).encode()


def _messages(messages: list, task: str) -> tuple[str, list[dict]]:
    """Validate tool pairs and retain only message blocks supported by this profile."""
    if (
        not isinstance(messages, list)
        or not 2 <= len(messages) <= 2 * MAX_TOOL_CALLS + 2
        or len(messages) % 2
    ):
        raise ValueError('Invalid turn length')
    calls: dict[str, dict] = {}
    pending: set[str] = set()
    for i, message in enumerate(messages):
        assistant = i % 2 == 1
        if message['role'] != ('assistant' if assistant else 'user'):
            raise ValueError('Invalid message order')
        blocks = message['content']
        if not isinstance(blocks, list) or not blocks:
            raise ValueError('Invalid message content')
        messages[i] = {'role': message['role'], 'content': blocks}
        if i == 0:
            if blocks != [{'text': task}]:
                raise ValueError('Mismatched turn')
            continue
        if i == len(messages) - 1:
            if pending or len(blocks) != 1 or set(blocks[0]) != {'text'}:
                raise ValueError('Unfinished turn')
            return bounded_text(blocks[0]['text']), list(calls.values())
        for block in blocks:
            if assistant and set(block) == {'text'}:
                bounded_text(block['text'])
                continue
            kind = 'toolUse' if assistant else 'toolResult'
            if set(block) != {kind}:
                raise ValueError('Unsupported message block')
            item = block[kind]
            ident = item['toolUseId']
            if not re.fullmatch(r'[\w.:-]{1,256}', ident):
                raise ValueError('Invalid call ID')
            if assistant:
                if (
                    ident in calls
                    or len(calls) >= MAX_TOOL_CALLS
                    or set(item) != {'toolUseId', 'name', 'input'}
                    or not isinstance(item['input'], dict)
                    or not re.fullmatch(r'[\w.:-]{1,128}', item['name'])
                ):
                    raise ValueError('Invalid tool call')
                pending.add(ident)
                calls[ident] = {'tool_call_id': ident, 'tool_name': item['name']}
            else:
                if (
                    ident not in pending
                    or set(item)
                    - {
                        'toolUseId',
                        'content',
                        'status',
                        'structuredContent',
                        'metadata',
                        'isError',
                    }
                    or item['status'] not in ('success', 'error')
                    or not isinstance(item['content'], list)
                    or any(
                        not isinstance(b, dict)
                        or not (
                            (set(b) == {'text'} and isinstance(b['text'], str))
                            or set(b) == {'json'}
                        )
                        for b in item['content']
                    )
                ):
                    raise ValueError('Invalid tool result')
                # MCP may duplicate the model-visible content in structuredContent
                # and attach private server metadata. Only restore model fields.
                if not item['content'] and 'structuredContent' in item:
                    item['content'] = [{'json': item['structuredContent']}]
                block[kind] = {
                    key: item[key] for key in ('toolUseId', 'content', 'status')
                }
                pending.remove(ident)
                calls[ident]['tool_success'] = item['status'] == 'success'
        if bool(pending) != assistant:
            raise ValueError('Unpaired tool result')
    raise ValueError('Missing reply')


@dataclass
class AgentTurn:
    thread: UUID
    user: UUID
    message: UUID
    claim: Claim
    session: str = field(repr=False, default='null')
    calls: list[dict] = field(default_factory=list)
    current: list[dict] = field(default_factory=list, repr=False)

    def _checkpoint_owner(self) -> dict[str, str]:
        return {
            'thread_id': str(self.thread),
            'user_id': str(self.user),
            'binding_digest': self.claim.binding_digest,
        }

    @classmethod
    async def load(
        cls,
        pool: AsyncPostgresConnectionPool,
        claim: Claim,
        message: UUID,
    ) -> AgentTurn:
        """Load history only for the job to which the runtime assigned the pending message."""
        c = claim.claim_input
        row = await pool.fetchrow(
            """SELECT t.id,t.user_id,t.agent_snapshot FROM marie_runtime.agent_thread t
               JOIN marie_runtime.organization_membership m
               ON m.user_id=t.user_id AND m.organization_id=t.organization_id AND m.status='active'
               WHERE t.pending_turn_id=%s AND t.pending_job_id=%s AND t.organization_id=%s
                 AND NOT t.is_archived""",
            message,
            c.job_id,
            c.organization_id,
        )
        if not row:
            raise PermissionError('Unavailable agent session')
        turn = cls(row['id'], row['user_id'], message, claim)
        blob = row['agent_snapshot']
        if blob is not None:
            try:
                snapshot = json.loads(blob)
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValueError(
                    'Unreadable agent snapshot. Migrate the snapshot or start a new thread.'
                ) from None
            if (
                not isinstance(snapshot, dict)
                or snapshot.pop('owner', None) != turn._checkpoint_owner()
            ):
                raise PermissionError(
                    'Agent snapshot does not match this thread and deployment'
                )
            turn.session = bounded_text(_encode(snapshot).decode())
        return turn

    def accept(self, raw: str, task: str) -> str:
        """Validate the current turn before sending the answer to output guards."""
        snapshot = json.loads(raw)
        if not isinstance(snapshot, dict) or any(
            snapshot.get(k) != v for k, v in SNAPSHOT_HEADER.items()
        ):
            raise ValueError('Unexpected Strands snapshot')
        try:
            current = snapshot['data']['messages']
            answer, self.calls = _messages(current, task)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError('Invalid Strands messages') from exc
        self.current = current
        return answer

    def _checkpoint(self, reply: str) -> tuple[bytes, list[dict]]:
        current, calls = self.current, self.calls
        if not current:
            raise ValueError('Missing completed agent answer')
        if current[-1]['content'] != [{'text': reply}]:
            # Output guards changed the answer. Drop the raw reply and tool data.
            calls = []
            current = [current[0], {'role': 'assistant', 'content': [{'text': reply}]}]
        previous = json.loads(self.session)
        history = previous['data']['messages'] if previous else []
        messages = history + current
        snapshot = {
            **SNAPSHOT_HEADER,
            'owner': self._checkpoint_owner(),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'data': {'messages': messages},
        }
        raw = _encode(snapshot)
        if history and (len(raw) > CHECKPOINT_LIMIT or len(messages) > 128):
            # Each removed message frees its compact JSON and one comma.
            # Stop only at a user prompt, never in the middle of a tool exchange.
            size = len(raw)
            for start, old in enumerate(history, 1):
                size -= len(_encode(old)) + 1
                if (
                    size <= CHECKPOINT_LIMIT
                    and len(messages) - start <= 128
                    and messages[start]['role'] == 'user'
                    and 'text' in messages[start]['content'][0]
                ):
                    break
            del messages[:start]
            raw = _encode(snapshot)
        if len(raw) > CHECKPOINT_LIMIT or len(messages) > 128:
            # Keep the completed turn without its large tool data. Even a
            # bounded prompt or reply may expand beyond the limit in JSON.
            messages[:] = [current[0], current[-1]]
            raw = _encode(snapshot)
            for index, label in ((1, 'reply'), (0, 'prompt')):
                if len(raw) <= CHECKPOINT_LIMIT:
                    break
                messages[index] = {
                    'role': messages[index]['role'],
                    'content': [{'text': f'[Long {label} saved in transcript]'}],
                }
                raw = _encode(snapshot)
        return raw, calls

    async def publish(
        self, tx: AsyncPostgresConnection, reply: str, status: str
    ) -> None:
        """Append once in the same transaction as result publication."""
        c = self.claim.claim_input
        if status not in {'completed', 'blocked', 'escalated'}:
            raise ValueError('Cannot publish an unfinished agent turn')
        reply = bounded_text(reply)
        blob, calls = self._checkpoint(reply) if status == 'completed' else (None, [])
        entries = [{'role': 'tool', **call} for call in calls]
        entries.append({'role': 'assistant', 'content': reply})
        if not await tx.fetchval(
            """UPDATE marie_runtime.agent_thread t SET pending_turn_id=NULL,pending_job_id=NULL,
               agent_snapshot=coalesce(%s,agent_snapshot),updated_at=clock_timestamp(),last_message_at=clock_timestamp()
               WHERE id=%s AND user_id=%s AND organization_id=%s AND pending_turn_id=%s AND pending_job_id=%s
               AND NOT t.is_archived
               AND EXISTS (SELECT FROM marie_runtime.organization_membership m WHERE m.user_id=t.user_id
                   AND m.organization_id=t.organization_id AND m.status='active')
               RETURNING true""",
            blob,
            self.thread,
            self.user,
            c.organization_id,
            self.message,
            c.job_id,
        ):
            raise PermissionError('Lost agent turn ownership')
        await tx.execute(
            """INSERT INTO marie_runtime.agent_message
               (thread_id,turn_id,job_id,run_attempt_id,role,content,tool_call_id,tool_name,tool_success,created_at)
               SELECT %s,%s,%s,%s,entry->>'role',entry->>'content',entry->>'tool_call_id',
                      entry->>'tool_name',(entry->>'tool_success')::boolean,
                      statement_timestamp() + ord * interval '1 microsecond'
               FROM jsonb_array_elements(%s) WITH ORDINALITY AS batch(entry,ord)""",
            self.thread,
            self.message,
            c.job_id,
            c.run_attempt_id,
            Jsonb(entries),
        )
