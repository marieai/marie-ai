"""Validate the pinned Strands invoice checkpoint before it crosses the guest boundary."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from uuid import UUID

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

TOOL = 'publish_invoice_note'
SLOT = 'invoice-note'
SDK_VERSION = '1.69.0'
MAX_CHECKPOINT = 768 * 1024


def canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(',', ':'),
        allow_nan=False,
    ).encode()


@dataclass(frozen=True)
class Proposal:
    checkpoint: bytes
    checkpoint_digest: str
    proposal_digest: str
    interrupt_id: str
    tool_use_id: str
    note: str


def _text_blocks(content: list) -> bool:
    return bool(content) and all(
        set(block) == {'text'} and isinstance(block['text'], str) for block in content
    )


def _history(messages: list) -> bool:
    if (
        not isinstance(messages, list)
        or len(messages) < 2
        or len(messages) % 2
        or messages[0]['role'] != 'user'
        or not _text_blocks(messages[0]['content'])
    ):
        return False
    seen = set()
    for index in range(1, len(messages), 2):
        assistant = messages[index]
        if assistant['role'] != 'assistant' or not all(
            (set(block) == {'text'} and isinstance(block['text'], str))
            or set(block) == {'toolUse'}
            for block in assistant['content']
        ):
            return False
        (call,) = [b['toolUse'] for b in assistant['content'] if 'toolUse' in b]
        call_id, note = call['toolUseId'], call['input']['note']
        if (
            set(call) != {'toolUseId', 'name', 'input'}
            or call['name'] != TOOL
            or set(call['input']) != {'note'}
            or not isinstance(call_id, str)
            or not 0 < len(call_id) <= 256
            or call_id in seen
            or not isinstance(note, str)
            or not note.strip()
            or len(note.encode()) > 4096
            or '\0' in note
        ):
            return False
        seen.add(call_id)
        if index == len(messages) - 1:
            return True
        result_message = messages[index + 1]
        (block,) = result_message['content']
        if result_message['role'] != 'user' or set(block) != {'toolResult'}:
            return False
        result = block['toolResult']
        if (
            set(result) != {'toolUseId', 'status', 'content'}
            or result['toolUseId'] != call_id
            or result['status'] not in {'success', 'error'}
            or not _text_blocks(result['content'])
        ):
            return False
    return False


def _pending(snapshot: dict) -> tuple[str, str, str]:
    try:
        data = snapshot['data']
        interrupt = data['interrupt_state']
        (iid,) = interrupt['interrupts']
        item = interrupt['interrupts'][iid]
        pending = interrupt['pending_tool_execution']
        message = pending['assistant_message']
        calls = [block['toolUse'] for block in message['content'] if 'toolUse' in block]
        (call,) = calls
        call_id, note = call['toolUseId'], call['input']['note']
        valid = (
            set(snapshot)
            <= {'scope', 'created_at', 'schema_version', 'app_data', 'data'}
            and snapshot['scope'] == 'agent'
            and snapshot['schema_version'] == '1.0'
            and snapshot.get('app_data', {}) == {}
            and set(data)
            == {
                'messages',
                'state',
                'interrupt_state',
                'model_state',
                'conversation_manager_state',
            }
            and data['state'] == {}
            and data['model_state'] == {}
            and data['conversation_manager_state']['__name__']
            == 'SlidingWindowConversationManager'
            and set(data['conversation_manager_state'])
            <= {'__name__', 'removed_message_count', 'model_call_count'}
            and data['conversation_manager_state'].get('removed_message_count', 0) == 0
            and interrupt['activated'] is True
            and interrupt.get('context') == {}
            and set(interrupt)
            == {'activated', 'context', 'interrupts', 'pending_tool_execution'}
            and isinstance(iid, str)
            and 0 < len(iid) <= 512
            and item['id'] == iid
            and item['name'] == 'strands:human-in-the-loop'
            and item['response'] is None
            and set(pending) == {'assistant_message', 'completed_tool_results'}
            and pending['completed_tool_results'] == []
            and _history(data['messages'])
            and message['role'] == 'assistant'
            and message == data['messages'][-1]
            and all(
                set(block) in ({'text'}, {'toolUse'}) for block in message['content']
            )
            and call['name'] == TOOL
            and set(call['input']) == {'note'}
            and isinstance(call_id, str)
            and 0 < len(call_id) <= 256
            and isinstance(note, str)
            and note.strip()
            and len(note.encode()) <= 4096
            and '\0' not in note
        )
    except (AttributeError, KeyError, IndexError, ValueError, TypeError) as error:
        raise ValueError('Invalid pending invoice checkpoint') from error
    if not valid:
        raise ValueError('Invalid pending invoice checkpoint')
    return iid, call_id, note


def _wait_uuid(value: str) -> str:
    try:
        return str(UUID(str(value)))
    except ValueError as error:
        raise ValueError('Invalid checkpoint suspension UUID') from error


class ReviewCheckpoint:
    """Encrypt native snapshots with a deployment key shared by authorized workers."""

    def __init__(
        self, key: bytes, *, previous_keys: tuple[bytes, ...] | list[bytes] = ()
    ) -> None:
        keys = [key, *previous_keys]
        if any(len(k) != 32 for k in keys):
            raise ValueError('Expected a 256-bit checkpoint key')
        self._ciphers = {
            hashlib.sha256(b'marie-invoice-key-v1' + k).digest()[:8]: AESGCM(k)
            for k in keys
        }
        self.active_id = next(iter(self._ciphers))
        self.key_ids = [k.hex() for k in self._ciphers]

    def freeze(
        self,
        snapshot: dict,
        *,
        organization_id: str,
        job: str,
        input_digest: str,
        profile: str,
        suspension_id: str,
        previous_snapshot: dict | None = None,
    ) -> Proposal:
        suspension_id = _wait_uuid(suspension_id)
        body = canonical(snapshot)
        if len(body) > MAX_CHECKPOINT:
            raise ValueError('Checkpoint exceeds the invoice limit')
        interrupt_id, call_id, note = _pending(snapshot)
        if previous_snapshot is not None:
            _pending(previous_snapshot)
            previous_messages = previous_snapshot['data']['messages']
            messages = snapshot['data']['messages']
            if (
                len(messages) != len(previous_messages) + 2
                or messages[: len(previous_messages)] != previous_messages
            ):
                raise ValueError('Checkpoint rewrites previously authorized history')
        aad = canonical(
            [SDK_VERSION, organization_id, job, suspension_id, input_digest, profile]
        )
        nonce = os.urandom(12)
        operation = canonical(
            [
                3,
                organization_id,
                job,
                suspension_id,
                input_digest,
                SLOT,
                TOOL,
                call_id,
                {'note': note},
            ]
        )
        return Proposal(
            self.active_id
            + nonce
            + self._ciphers[self.active_id].encrypt(nonce, body, aad + self.active_id),
            hashlib.sha256(body).hexdigest(),
            hashlib.sha256(operation).hexdigest(),
            interrupt_id,
            call_id,
            note,
        )

    def restore(
        self,
        checkpoint: bytes,
        organization_id: str,
        job: str,
        input_digest: str,
        profile: str,
        *,
        suspension_id: str,
        binding: tuple[str, str, str, str] | None = None,
    ) -> dict:
        suspension_id = _wait_uuid(suspension_id)
        aad = canonical(
            [SDK_VERSION, organization_id, job, suspension_id, input_digest, profile]
        )
        return self._open(checkpoint, aad, binding)

    def restore_legacy(
        self,
        checkpoint: bytes,
        owner_scope: str,
        job: str,
        input_digest: str,
        profile: str,
        *,
        generation: int,
        binding: tuple[str, str, str, str],
    ) -> dict:
        """Open retained checkpoints using the exact inputs originally authenticated."""
        aad = canonical(
            [SDK_VERSION, owner_scope, job, generation, input_digest, profile]
        )
        return self._open(checkpoint, aad, binding)

    def _open(
        self, checkpoint: bytes, aad: bytes, binding: tuple[str, str, str, str] | None
    ) -> dict:
        if len(checkpoint) > MAX_CHECKPOINT + 36:
            raise ValueError('Oversized encrypted checkpoint')
        key_id = checkpoint[:8]
        if key_id not in self._ciphers:
            raise ValueError('Checkpoint key unavailable')
        data = json.loads(
            self._ciphers[key_id].decrypt(
                checkpoint[8:20], checkpoint[20:], aad + key_id
            )
        )
        ids = _pending(data)
        if binding is not None and binding != (
            hashlib.sha256(canonical(data)).hexdigest(),
            *ids,
        ):
            raise ValueError('Stored checkpoint conflicts with review binding')
        return data
