"""Validate the pinned Strands invoice checkpoint before it crosses the guest boundary."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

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
            and len(data['messages']) == 2
            and data['messages'][0]['role'] == 'user'
            and all(
                set(block) == {'text'} and isinstance(block['text'], str)
                for block in data['messages'][0]['content']
            )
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
        tenant: str,
        job: str,
        input_digest: str,
        profile: str,
        generation: int = 1,
    ) -> Proposal:
        body = canonical(snapshot)
        if len(body) > MAX_CHECKPOINT:
            raise ValueError('Checkpoint exceeds the invoice limit')
        interrupt_id, call_id, note = _pending(snapshot)
        aad = canonical([SDK_VERSION, tenant, job, generation, input_digest, profile])
        nonce = os.urandom(12)
        operation = canonical(
            [1, tenant, job, input_digest, SLOT, TOOL, {'note': note}]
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
        tenant: str,
        job: str,
        input_digest: str,
        profile: str,
        *,
        generation: int = 1,
        binding: tuple[str, str, str, str] | None = None,
    ) -> dict:
        if len(checkpoint) > MAX_CHECKPOINT + 36:
            raise ValueError('Oversized encrypted checkpoint')
        aad = canonical([SDK_VERSION, tenant, job, generation, input_digest, profile])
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
