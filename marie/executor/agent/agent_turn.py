"""Persist a completed agent turn alongside the winning scheduled job."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID

from marie.agent.turn_session import session_state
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
    artifacts: dict[str, tuple[dict, bytes]] = field(default_factory=dict, repr=False)
    skills: tuple[str, ...] = ()
    restored: bool = False
    review_all_tools: bool = False
    state: dict = field(default_factory=dict, repr=False)
    current: list[dict] = field(default_factory=list, repr=False)
    private_turns: list[dict] = field(default_factory=list, repr=False)
    composition_result: dict | None = field(default=None, repr=False)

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
            """SELECT t.id,t.user_id,t.agent_snapshot
               FROM marie_runtime.agent_thread t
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
            session_state(snapshot)
            # These display records must never become model context.
            turn.private_turns = snapshot.pop('compositionTurns', [])
            turn.restored = True
        else:
            snapshot = {
                **SNAPSHOT_HEADER,
                'created_at': datetime.now(timezone.utc).isoformat(),
                'data': {'messages': []},
            }
        # Only the host supplies the stable Strands ID. Keep membership and binding metadata private.
        snapshot['app_data'] = {'session_id': str(turn.thread)}
        turn.session = bounded_text(_encode(snapshot).decode())
        return turn

    def accept(self, raw: str, task: str) -> str:
        """Validate the current turn before sending the answer to output guards."""
        snapshot = json.loads(raw)
        state = session_state(snapshot)
        try:
            current = snapshot['data']['messages']
            answer, self.calls = _messages(current, task)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError('Invalid Strands messages') from exc
        # Strands loads inline instructions inside the guest. Only count a
        # named activation when both the package and SDK state confirm it.
        if self.skills:
            activated = state.get('state', {}).get('agent_skills', {})
            names = (
                activated.get('activated_skills', [])
                if isinstance(activated, dict)
                else []
            )
            by_id = {call['tool_call_id']: call for call in self.calls}
            for message in current:
                for block in message['content']:
                    use = block.get('toolUse')
                    if use and use['name'] == 'skills':
                        call = by_id[use['toolUseId']]
                        name = use['input'].get('skill_name')
                        if (
                            name in self.skills
                            and isinstance(names, list)
                            and name in names
                        ):
                            call['tool_name'] = f'skill:{name}'
                        else:
                            call['tool_success'] = False
        self.state = state
        self.current = current
        return answer

    def accept_composition(self, members: list[dict], tools: list[dict]) -> None:
        """Attach host-observed member results to this private turn only."""
        # Distinct members can reuse a model-issued ID. Never attribute an
        # ambiguous call to the wrong visit or violate the receipt index.
        ids = [tool['callId'] for tool in tools]
        unique = [tool for tool in tools if ids.count(tool['callId']) == 1]
        self.calls = [
            {
                'tool_call_id': tool['callId'],
                'tool_name': tool['name'],
                'tool_success': tool['success'],
            }
            for tool in unique
        ]
        self.composition_result = {
            'turnId': str(self.message),
            'attemptId': str(self.claim.claim_input.run_attempt_id),
            'members': members,
            'tools': unique,
        }

    def attach_searches(self, searches: list[dict]) -> None:
        """Keep host-observed search details outside model history and public metrics."""
        if self.composition_result is None:
            self.composition_result = {
                'turnId': str(self.message),
                'attemptId': str(self.claim.claim_input.run_attempt_id),
                'members': [],
                'tools': [],
            }
        self.composition_result['searches'] = searches

    def _checkpoint(self, reply: str) -> tuple[bytes, list[dict]]:
        current, calls = self.current, self.calls
        if not current:
            raise ValueError('Missing completed agent answer')
        previous = json.loads(self.session)
        state = self.state
        if current[-1]['content'] != [{'text': reply}]:
            # Output guards changed the answer. Drop the raw reply and tool data.
            # Changes to state can also carry the unguarded reply.
            state = session_state(previous) if previous else {}
            calls = []
            current = [current[0], {'role': 'assistant', 'content': [{'text': reply}]}]
        history = previous['data']['messages'] if previous else []
        # The next VM edits the published file. Replaying previous Python source,
        # stdout and tracebacks can exhaust a small model's context before it runs.
        # Keep all receipts for inspection and preserve mixed tool batches intact.
        messages = history + [current[0]]
        for index in range(1, len(current) - 1, 2):
            tools = [
                block['toolUse']['name']
                for block in current[index]['content']
                if 'toolUse' in block
            ]
            if self.artifacts and tools and set(tools) == {'execute_python'}:
                continue
            messages.extend(current[index : index + 2])
        messages.append(current[-1])
        snapshot = {
            **SNAPSHOT_HEADER,
            'owner': self._checkpoint_owner(),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'data': {**state, 'messages': messages},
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
        if len(raw) > CHECKPOINT_LIMIT:
            raise ValueError('Agent state exceeds the session checkpoint limit')
        # Preserve the conversation first. Keep only as much inspection data
        # as fits the existing bounded snapshot after the output guards pass.
        records = self.private_turns.copy()
        if self.composition_result and current is self.current:
            records.append(self.composition_result)
        kept = []
        remaining = CHECKPOINT_LIMIT - len(raw) - len(b',"compositionTurns":[]')
        for record in reversed(records):
            size = len(_encode(record)) + bool(kept)
            if size <= remaining:
                kept.append(record)
                remaining -= size
        if kept:
            snapshot['compositionTurns'] = list(reversed(kept))
            raw = _encode(snapshot)
        return raw, calls

    async def publish(
        self,
        tx: AsyncPostgresConnection,
        reply: str,
        status: str,
        *,
        checkpoint_limit: int = 0,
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
        # Files never enter the model snapshot. Publish only observed, successful
        # calls that survived output guards and won the job's commit transaction.
        for call in calls:
            entry = self.artifacts.get(call['tool_call_id'])
            if (
                not entry
                or call['tool_name'] != 'publish_artifact'
                or not call['tool_success']
            ):
                continue
            meta, data = entry
            await tx.execute(
                """INSERT INTO marie_runtime.agent_artifact(id,reply_id,name,digest,content)
                   SELECT %s,id,%s,%s,%s FROM marie_runtime.agent_message
                   WHERE thread_id=%s AND turn_id=%s AND role='assistant' AND run_attempt_id=%s""",
                UUID(meta['id']),
                meta['name'],
                meta['digest'],
                data,
                self.thread,
                self.message,
                c.run_attempt_id,
            )
        if blob is not None and checkpoint_limit:
            # The thread UPDATE above serializes publication with restores.
            await tx.execute(
                """INSERT INTO marie_runtime.agent_checkpoint (thread_id,turn_id,snapshot)
                   VALUES (%s,%s,%s)""",
                self.thread,
                self.message,
                blob,
            )
            await tx.execute(
                """DELETE FROM marie_runtime.agent_checkpoint WHERE thread_id=%s
                   AND sequence_id IN (
                       SELECT sequence_id FROM marie_runtime.agent_checkpoint
                       WHERE thread_id=%s ORDER BY sequence_id DESC OFFSET %s
                   )""",
                self.thread,
                self.thread,
                checkpoint_limit,
            )
