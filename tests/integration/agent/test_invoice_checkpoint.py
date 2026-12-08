import copy

import pytest

pytest.importorskip('marie_workflow_examples')


def pending_snapshot():
    call = {
        'toolUseId': 't-1',
        'name': 'publish_invoice_note',
        'input': {'note': 'Total 25.00'},
    }
    assistant = {'role': 'assistant', 'content': [{'toolUse': call}]}
    pending = {
        'assistant_message': copy.deepcopy(assistant),
        'completed_tool_results': [],
    }
    return {
        'scope': 'agent',
        'schema_version': '1.0',
        'created_at': '2026-12-03T12:00:00Z',
        'app_data': {},
        'data': {
            'messages': [{'role': 'user', 'content': [{'text': 'invoice'}]}, assistant],
            'state': {},
            'model_state': {},
            'conversation_manager_state': {
                '__name__': 'SlidingWindowConversationManager'
            },
            'interrupt_state': {
                'activated': True,
                'context': {},
                'interrupts': {
                    'opaque': {
                        'id': 'opaque',
                        'name': 'strands:human-in-the-loop',
                        'reason': 'Display only',
                        'response': None,
                    }
                },
                'pending_tool_execution': pending,
            },
        },
    }


def test_checkpoint_validated_and_bound_to_job():
    from cryptography.exceptions import InvalidTag
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'x' * 32)
    snapshot = pending_snapshot()
    proposal = codec.freeze(
        snapshot, tenant='org', job='job1', input_digest='a' * 64, profile='b' * 64
    )
    assert proposal.note == 'Total 25.00'
    assert b'Total' not in proposal.checkpoint
    assert (
        codec.restore(proposal.checkpoint, 'org', 'job1', 'a' * 64, 'b' * 64)
        == snapshot
    )
    with pytest.raises(InvalidTag):
        codec.restore(proposal.checkpoint, 'org', 'job2', 'a' * 64, 'b' * 64)
    snap = pending_snapshot()
    snap['data']['messages'][-1]['content'][0]['toolUse']['input']['note'] = 'Changed'
    with pytest.raises(ValueError):
        codec.freeze(
            snap, tenant='org', job='job1', input_digest='a' * 64, profile='b' * 64
        )
    snap = pending_snapshot()
    snap['data']['model_state'] = {'endpoint': 'external'}
    with pytest.raises(ValueError):
        codec.freeze(
            snap, tenant='org', job='job1', input_digest='a' * 64, profile='b' * 64
        )


def test_rotation_reads_old_key_only_while_it_is_in_keyring():
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    previous = ReviewCheckpoint(b'1' * 32)
    frozen = previous.freeze(
        pending_snapshot(),
        tenant='org',
        job='job',
        input_digest='hash',
        profile='profile',
    )
    rotated = ReviewCheckpoint(b'2' * 32, previous_keys=[b'1' * 32])
    assert (
        rotated.restore(frozen.checkpoint, 'org', 'job', 'hash', 'profile')
        == pending_snapshot()
    )
    assert len(rotated.key_ids) == 2
    with pytest.raises(ValueError):
        ReviewCheckpoint(b'2' * 32).restore(
            frozen.checkpoint, 'org', 'job', 'hash', 'profile'
        )


def test_restored_checkpoint_matches_authorized_generation_and_call():
    from cryptography.exceptions import InvalidTag
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'z' * 32)
    proposal = codec.freeze(
        pending_snapshot(),
        tenant='t',
        job='j',
        input_digest='d',
        profile='p',
        generation=1,
    )
    with pytest.raises(InvalidTag):
        codec.restore(proposal.checkpoint, 't', 'j', 'd', 'p', generation=2)
    with pytest.raises(ValueError, match='binding'):
        codec.restore(
            proposal.checkpoint,
            't',
            'j',
            'd',
            'p',
            generation=1,
            binding=(
                proposal.checkpoint_digest,
                'wrong',
                proposal.tool_use_id,
                proposal.note,
            ),
        )
