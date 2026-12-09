import copy

import pytest

pytest.importorskip('marie_workflow_examples')

FIRST_WAIT = '85ab772e-f87c-4df1-9218-e2be25e71dc3'
SECOND_WAIT = '04bef4ef-8241-4f8e-ad88-d25c22c1d592'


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
        snapshot,
        suspension_id=FIRST_WAIT,
        organization_id='org',
        job='job1',
        input_digest='a' * 64,
        profile='b' * 64,
    )
    assert proposal.note == 'Total 25.00'
    assert b'Total' not in proposal.checkpoint
    assert (
        codec.restore(
            proposal.checkpoint,
            'org',
            'job1',
            'a' * 64,
            'b' * 64,
            suspension_id=FIRST_WAIT,
        )
        == snapshot
    )
    with pytest.raises(InvalidTag):
        codec.restore(
            proposal.checkpoint,
            'org',
            'job2',
            'a' * 64,
            'b' * 64,
            suspension_id=FIRST_WAIT,
        )
    snap = pending_snapshot()
    snap['data']['messages'][-1]['content'][0]['toolUse']['input']['note'] = 'Changed'
    with pytest.raises(ValueError):
        codec.freeze(
            snap,
            suspension_id=FIRST_WAIT,
            organization_id='org',
            job='job1',
            input_digest='a' * 64,
            profile='b' * 64,
        )
    snap = pending_snapshot()
    snap['data']['model_state'] = {'endpoint': 'external'}
    with pytest.raises(ValueError):
        codec.freeze(
            snap,
            suspension_id=FIRST_WAIT,
            organization_id='org',
            job='job1',
            input_digest='a' * 64,
            profile='b' * 64,
        )


def test_rotation_reads_old_key_only_while_it_is_in_keyring():
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    previous = ReviewCheckpoint(b'1' * 32)
    frozen = previous.freeze(
        pending_snapshot(),
        suspension_id=FIRST_WAIT,
        organization_id='org',
        job='job',
        input_digest='hash',
        profile='profile',
    )
    rotated = ReviewCheckpoint(b'2' * 32, previous_keys=[b'1' * 32])
    assert (
        rotated.restore(
            frozen.checkpoint, 'org', 'job', 'hash', 'profile', suspension_id=FIRST_WAIT
        )
        == pending_snapshot()
    )
    assert len(rotated.key_ids) == 2
    with pytest.raises(ValueError):
        ReviewCheckpoint(b'2' * 32).restore(
            frozen.checkpoint, 'org', 'job', 'hash', 'profile', suspension_id=FIRST_WAIT
        )


def test_restored_checkpoint_matches_authorized_wait_and_call():
    from cryptography.exceptions import InvalidTag
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'z' * 32)
    proposal = codec.freeze(
        pending_snapshot(),
        organization_id='t',
        job='j',
        input_digest='d',
        profile='p',
        suspension_id=FIRST_WAIT,
    )
    with pytest.raises(InvalidTag):
        codec.restore(
            proposal.checkpoint, 't', 'j', 'd', 'p', suspension_id=SECOND_WAIT
        )
    with pytest.raises(ValueError, match='binding'):
        codec.restore(
            proposal.checkpoint,
            't',
            'j',
            'd',
            'p',
            suspension_id=FIRST_WAIT,
            binding=(
                proposal.checkpoint_digest,
                'wrong',
                proposal.tool_use_id,
                proposal.note,
            ),
        )


def second_snapshot():
    snapshot = pending_snapshot()
    first = copy.deepcopy(snapshot['data']['messages'][-1])
    pending = snapshot['data']['messages'][-1]
    pending['content'][0]['toolUse']['toolUseId'] = 't-2'
    snapshot['data']['messages'][1:1] = [
        first,
        {
            'role': 'user',
            'content': [
                {
                    'toolResult': {
                        'toolUseId': 't-1',
                        'status': 'success',
                        'content': [{'text': 'receipt-1'}],
                    }
                }
            ],
        },
    ]
    snapshot['data']['interrupt_state']['pending_tool_execution'][
        'assistant_message'
    ] = copy.deepcopy(pending)
    return snapshot


def test_checkpoint_preserves_prior_receipt_across_second_wait():
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'x' * 32)
    snapshot = second_snapshot()
    proposal = codec.freeze(
        snapshot,
        organization_id='t',
        job='j',
        input_digest='d',
        profile='p',
        suspension_id=SECOND_WAIT,
    )
    restored = codec.restore(
        proposal.checkpoint,
        't',
        'j',
        'd',
        'p',
        suspension_id=SECOND_WAIT,
        binding=(
            proposal.checkpoint_digest,
            proposal.interrupt_id,
            't-2',
            'Total 25.00',
        ),
    )
    assert restored == snapshot
    first = codec.freeze(
        pending_snapshot(),
        organization_id='t',
        job='j',
        input_digest='d',
        profile='p',
        suspension_id=FIRST_WAIT,
    )
    assert first.proposal_digest != proposal.proposal_digest


@pytest.mark.parametrize(
    'mutation',
    [
        'foreign_tool',
        'orphan_receipt',
        'duplicate_call',
        'unanswered_call',
        'hidden_content',
    ],
)
def test_checkpoint_rejects_invalid_previous_tool_history(mutation):
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    snapshot = second_snapshot()
    messages = snapshot['data']['messages']
    if mutation == 'foreign_tool':
        messages[1]['content'][0]['toolUse']['name'] = 'unapproved_tool'
    elif mutation == 'orphan_receipt':
        messages[2]['content'][0]['toolResult']['toolUseId'] = 'unknown'
    elif mutation == 'duplicate_call':
        messages[1]['content'][0]['toolUse']['toolUseId'] = 't-2'
        messages[2]['content'][0]['toolResult']['toolUseId'] = 't-2'
    elif mutation == 'unanswered_call':
        del messages[2]
    else:
        messages[2]['content'].append({'image': {'source': {'bytes': 'secret'}}})
    with pytest.raises(ValueError, match='checkpoint'):
        ReviewCheckpoint(b'x' * 32).freeze(
            snapshot,
            organization_id='t',
            job='j',
            input_digest='d',
            profile='p',
            suspension_id=SECOND_WAIT,
        )


@pytest.mark.parametrize('mutation', ['receipt', 'call', 'interrupt'])
def test_restore_rejects_changed_snapshot_against_original_binding(mutation):
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'x' * 32)
    snapshot = second_snapshot()
    original = codec.freeze(
        snapshot,
        organization_id='t',
        job='j',
        input_digest='d',
        profile='p',
        suspension_id=SECOND_WAIT,
    )
    if mutation == 'receipt':
        snapshot['data']['messages'][2]['content'][0]['toolResult']['content'][0][
            'text'
        ] = 'forged receipt'
    elif mutation == 'call':
        snapshot['data']['messages'][-1]['content'][0]['toolUse']['input'][
            'note'
        ] = 'Changed'
        snapshot['data']['interrupt_state']['pending_tool_execution'][
            'assistant_message'
        ] = copy.deepcopy(snapshot['data']['messages'][-1])
    else:
        item = snapshot['data']['interrupt_state']['interrupts'].pop('opaque')
        item['id'] = 'changed-interrupt'
        snapshot['data']['interrupt_state']['interrupts']['changed-interrupt'] = item
    changed = codec.freeze(
        snapshot,
        organization_id='t',
        job='j',
        input_digest='d',
        profile='p',
        suspension_id=SECOND_WAIT,
    )
    with pytest.raises(ValueError, match='binding'):
        codec.restore(
            changed.checkpoint,
            't',
            'j',
            'd',
            'p',
            suspension_id=SECOND_WAIT,
            binding=(
                original.checkpoint_digest,
                original.interrupt_id,
                original.tool_use_id,
                original.note,
            ),
        )


@pytest.mark.parametrize('suspension_id', [True, 0, -1, 'not-a-uuid'])
def test_checkpoint_rejects_invalid_wait_uuid(suspension_id):
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'x' * 32)
    with pytest.raises(ValueError, match='UUID'):
        codec.freeze(
            pending_snapshot(),
            organization_id='t',
            job='j',
            input_digest='d',
            profile='p',
            suspension_id=suspension_id,
        )
    proposal = codec.freeze(
        pending_snapshot(),
        organization_id='t',
        job='j',
        input_digest='d',
        profile='p',
        suspension_id=FIRST_WAIT,
    )
    with pytest.raises(ValueError, match='UUID'):
        codec.restore(
            proposal.checkpoint, 't', 'j', 'd', 'p', suspension_id=suspension_id
        )


def test_next_wait_preserves_the_previously_authorized_history():
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'x' * 32)
    previous = pending_snapshot()
    snapshot = second_snapshot()
    codec.freeze(
        snapshot,
        organization_id='t',
        job='j',
        input_digest='d',
        profile='p',
        suspension_id=SECOND_WAIT,
        previous_snapshot=previous,
    )
    snapshot['data']['messages'][0]['content'][0]['text'] = 'Rewritten task'
    with pytest.raises(ValueError, match='history'):
        codec.freeze(
            snapshot,
            organization_id='t',
            job='j',
            input_digest='d',
            profile='p',
            suspension_id=SECOND_WAIT,
            previous_snapshot=previous,
        )


def test_checkpoint_binds_suspension_uuid_and_organization():
    from uuid import uuid4

    from cryptography.exceptions import InvalidTag
    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint

    codec = ReviewCheckpoint(b'x' * 32)
    wait = str(uuid4())
    proposal = codec.freeze(
        pending_snapshot(),
        organization_id='org',
        job='job:session',
        input_digest='d',
        profile='p',
        suspension_id=wait,
    )
    assert (
        codec.restore(
            proposal.checkpoint, 'org', 'job:session', 'd', 'p', suspension_id=wait
        )
        == pending_snapshot()
    )
    for org, job, other_wait in [
        ('other', 'job:session', wait),
        ('org', 'job:other', wait),
        ('org', 'job:session', str(uuid4())),
    ]:
        with pytest.raises(InvalidTag):
            codec.restore(
                proposal.checkpoint, org, job, 'd', 'p', suspension_id=other_wait
            )
