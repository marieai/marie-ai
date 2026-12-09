"""Run with MARIE_FIRECRACKER_ASSETS pointing to a built x86_64 guest profile."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import pytest


@pytest.fixture
def assets() -> Path:
    location = os.getenv('MARIE_FIRECRACKER_ASSETS')
    if not location:
        pytest.skip('build the KVM profile and set MARIE_FIRECRACKER_ASSETS')
    return Path(location)


@pytest.fixture
def invoice_assets() -> Path:
    pytest.importorskip('marie_workflow_examples')
    location = os.getenv('MARIE_INVOICE_FIRECRACKER_ASSETS')
    if not location:
        pytest.skip(
            'build the optional invoice profile and set MARIE_INVOICE_FIRECRACKER_ASSETS'
        )
    return Path(location)


def test_real_guest_starts_a_native_model_turn_and_tears_down(
    assets: Path, tmp_path: Path
) -> None:
    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.transport import Channel

    tmp_path = tmp_path / ('long-jail-path-' + 'x' * 100)
    tmp_path.mkdir()
    runner = FirecrackerRunner(
        assets / 'firecracker', assets / 'kernel', assets / 'rootfs', tmp_path
    )
    with runner.open(45) as connection:
        channel = Channel(connection)
        assert channel.receive() == (
            'ready',
            'boot',
            {'protocol': 1, 'capability': 'text'},
        )
        channel.send(
            'start',
            'turn',
            {
                'system_message': 'Be concise.',
                'model': 'aimock',
                'task': 'Read nonce 74917.',
            },
        )
        kind, ident, args = channel.receive()
        assert kind == 'model_request'
        assert '74917' in str(args['messages'])
        assert not args.get('tools')
        channel.send(
            'model_result',
            ident,
            {
                'completion': {
                    'id': 'cmpl-1',
                    'created': 1,
                    'object': 'chat.completion',
                    'model': 'aimock',
                    'choices': [
                        {
                            'index': 0,
                            'message': {'role': 'assistant', 'content': 'Nonce 74917'},
                            'finish_reason': 'stop',
                        }
                    ],
                }
            },
        )
        kind, ident, payload = channel.receive()
        assert (kind, ident, payload['text'].strip()) == (
            'terminal',
            'turn',
            'Nonce 74917',
        )
    assert list(tmp_path.iterdir()) == []


@pytest.fixture(scope='module')
def aimock() -> str:
    import subprocess
    from selectors import EVENT_READ, DefaultSelector

    script = Path(__file__).with_name('aimock.mjs')
    with subprocess.Popen(
        ['node', str(script)], stdout=subprocess.PIPE, text=True
    ) as server:
        try:
            with DefaultSelector() as selector:
                selector.register(server.stdout, EVENT_READ)
                assert selector.select(10), 'AIMock startup timed out'
            url = server.stdout.readline().strip()
            assert url.startswith('http://127.0.0.1:')
            yield url
        finally:
            server.terminate()
            server.wait(timeout=5)


def model_turn(channel, url: str) -> dict:
    import httpx

    kind, ident, body = channel.receive()
    assert kind == 'model_request'
    response = httpx.post(url + '/v1/chat/completions', json=body, timeout=5)
    response.raise_for_status()
    channel.send('model_result', ident, {'completion': response.json()})
    return body


@pytest.mark.parametrize(('amount', 'approved'), [('117.80', True), ('209.93', False)])
def test_native_invoice_interrupt_resumes_in_fresh_guest(
    invoice_assets: Path, tmp_path: Path, aimock: str, amount: str, approved: bool
) -> None:
    import hashlib

    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint
    from marie_workflow_examples.invoice.inputs import invoice_image
    from reportlab.pdfgen.canvas import Canvas

    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.transport import Channel

    pdf = tmp_path / 'fixture.pdf'
    document = Canvas(str(pdf))
    document.drawString(45, 50, f'Invoice total {amount}')
    document.save()

    drive = invoice_image(
        pdf, hashlib.sha256(pdf.read_bytes()).hexdigest(), tmp_path / 'input.ext4'
    )
    runs = tmp_path / 'runs'
    runs.mkdir(mode=0o700)
    runner = FirecrackerRunner(
        invoice_assets / 'firecracker',
        invoice_assets / 'kernel',
        invoice_assets / 'rootfs',
        runs,
    )
    with runner.open(45, input_image=drive) as conn:
        origin = Channel(conn)
        assert origin.receive()[0] == 'ready'
        origin.send(
            'start',
            'turn',
            {
                'model': 'aimock',
                'task': 'Review this invoice.',
                'durable': True,
            },
        )
        body = model_turn(origin, aimock)
        assert '[Page 1]' in str(body['messages'])
        kind, ident, pending = origin.receive()
        assert (kind, ident) == ('suspended', 'turn')
        assert pending['arguments'] == {'note': f'Invoice total {amount}'}
        assert pending['tool_use_id'] == 'call_invoice'
        codec = ReviewCheckpoint(os.urandom(32))
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        proposal = codec.freeze(
            pending['snapshot'],
            organization_id='demo',
            job='job',
            input_digest=digest,
            profile='pilot',
            suspension_id='faa3054c-43e8-4c49-8964-8c9cc4927c34',
        )
        restored = codec.restore(
            proposal.checkpoint,
            'demo',
            'job',
            digest,
            'pilot',
            suspension_id='faa3054c-43e8-4c49-8964-8c9cc4927c34',
        )
    assert list(runs.iterdir()) == []

    with runner.open(45, input_image=drive) as conn:
        continuation = Channel(conn)
        assert continuation.receive()[0] == 'ready'
        continuation.send(
            'resume',
            'turn',
            {
                'model': 'aimock',
                'snapshot': restored,
                'interrupt_id': pending['interrupt_id'],
                'approved': approved,
            },
        )
        if approved:
            kind, ident, call = continuation.receive()
            assert (kind, call['tool_use_id'], call['arguments']) == (
                'tool_request',
                pending['tool_use_id'],
                pending['arguments'],
            )
            continuation.send(
                'tool_result', ident, {'approved': True, 'result': 'receipt-415'}
            )
        body = model_turn(continuation, aimock)
        actual = next(
            message for message in body['messages'] if message['role'] == 'tool'
        )
        expected = 'receipt-415' if approved else 'CONFIRMATION_FAILED'
        assert expected in str(actual['content'])
        kind, _, final = continuation.receive()
        assert kind == 'terminal' and expected in final['text']
    assert list(runs.iterdir()) == []


def test_host_deadline_reaps_guest_blocked_in_model_call(
    assets: Path, tmp_path: Path
) -> None:
    import time

    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.transport import Channel

    runner = FirecrackerRunner(
        assets / 'firecracker', assets / 'kernel', assets / 'rootfs', tmp_path
    )
    started = time.monotonic()
    with runner.open(10) as connection:
        channel = Channel(connection)
        assert channel.receive()[0] == 'ready'
        channel.send(
            'start',
            'turn',
            {
                'system_message': 'Be concise.',
                'model': 'aimock',
                'task': 'Wait for a response.',
            },
        )
        assert channel.receive()[0] == 'model_request'
        connection.settimeout(15)
        with pytest.raises((EOFError, ConnectionResetError)):
            channel.receive()
    assert time.monotonic() - started < 16
    assert list(tmp_path.iterdir()) == []


def test_worker_receives_connected_real_guest_fd_and_releases_blocked_turn(
    assets: Path, tmp_path: Path
) -> None:
    import socket
    from threading import Thread

    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.supervisor import Supervisor, SupervisorClient
    from deploy.firecracker.transport import Channel

    runs = tmp_path / 'runs'
    runs.mkdir()
    runner = FirecrackerRunner(
        assets / 'firecracker', assets / 'kernel', assets / 'rootfs', runs
    )
    profile = 'd' * 64
    service = Supervisor(
        os.getuid(),
        profile,
        1,
        lambda job, attempt: (job, attempt) == ('job', 'attempt'),
        lambda key, slot, seconds, fd: runner.open(seconds),
    )
    path = tmp_path / 'control'
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(str(path))
        listener.listen()

        def acquire() -> None:
            control, _ = listener.accept()
            with control:
                service.handle(control)

        node = Thread(target=acquire)
        node.start()
        try:
            with SupervisorClient(path, 'job', 'attempt', profile, os.getuid()).open(
                40
            ) as connected:
                channel = Channel(connected)
                assert channel.receive() == (
                    'ready',
                    'boot',
                    {'protocol': 1, 'capability': 'text'},
                )
                channel.send(
                    'start',
                    'turn',
                    {
                        'system_message': 'Be concise.',
                        'model': 'aimock',
                        'task': 'Block on the model.',
                    },
                )
                assert channel.receive()[0] == 'model_request'
            assert list(runs.iterdir()) == []
        finally:
            node.join(5)
        assert not node.is_alive()


def _invoice_completion(channel, *, call_id=None, note=None, text=None):
    import json

    kind, ident, body = channel.receive()
    assert kind == 'model_request'
    message = {'role': 'assistant', 'content': text}
    if call_id:
        message['tool_calls'] = [
            {
                'id': call_id,
                'type': 'function',
                'function': {
                    'name': 'publish_invoice_note',
                    'arguments': json.dumps({'note': note}),
                },
            }
        ]
    channel.send(
        'model_result',
        ident,
        {
            'completion': {
                'id': 'cmpl-test',
                'created': 1,
                'object': 'chat.completion',
                'model': 'aimock',
                'choices': [
                    {
                        'index': 0,
                        'message': message,
                        'finish_reason': 'tool_calls' if call_id else 'stop',
                    }
                ],
            }
        },
    )
    return body


@pytest.mark.parametrize('approved', [True, False])
def test_native_invoice_two_waits_preserve_history_in_three_vms(
    invoice_assets, tmp_path, approved
):
    import hashlib

    from marie_workflow_examples.invoice.checkpoint import ReviewCheckpoint
    from marie_workflow_examples.invoice.inputs import invoice_image
    from reportlab.pdfgen.canvas import Canvas

    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.transport import Channel

    pdf = tmp_path / 'invoice.pdf'
    document = Canvas(str(pdf))
    document.drawString(45, 50, 'Invoice total 42.00')
    document.save()
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    drive = invoice_image(pdf, digest, tmp_path / 'input.ext4')
    runs = tmp_path / 'runs'
    runs.mkdir(mode=0o700)
    runner = FirecrackerRunner(
        invoice_assets / 'firecracker',
        invoice_assets / 'kernel',
        invoice_assets / 'rootfs',
        runs,
    )
    codec = ReviewCheckpoint(b'x' * 32)
    previous = None
    for generation in (1, 2, 3):
        with runner.open(45, input_image=drive) as conn:
            channel = Channel(conn)
            assert channel.receive()[0] == 'ready'
            if generation == 1:
                channel.send(
                    'start',
                    'turn',
                    {
                        'model': 'aimock',
                        'task': 'Publish both reviewed notes.',
                        'durable': True,
                    },
                )
            else:
                snapshot = codec.restore(
                    previous.checkpoint,
                    'demo',
                    'job',
                    digest,
                    'pilot',
                    suspension_id=wait_id,
                    binding=(
                        previous.checkpoint_digest,
                        previous.interrupt_id,
                        previous.tool_use_id,
                        previous.note,
                    ),
                )
                channel.send(
                    'resume',
                    'turn',
                    {
                        'model': 'aimock',
                        'snapshot': snapshot,
                        'interrupt_id': previous.interrupt_id,
                        'approved': approved,
                        'tool_use_id': previous.tool_use_id,
                        'name': 'publish_invoice_note',
                        'arguments': {'note': previous.note},
                    },
                )
                if approved:
                    kind, ident, call = channel.receive()
                    assert kind == 'tool_request'
                    assert call['tool_use_id'] == f'call-{generation - 1}'
                    channel.send(
                        'tool_result',
                        ident,
                        {'approved': True, 'result': f'receipt-{generation - 1}'},
                    )
            if generation < 3:
                body = _invoice_completion(
                    channel, call_id=f'call-{generation}', note=f'Note {generation}'
                )
                kind, _, pending = channel.receive()
                assert kind == 'suspended'
                wait_id = str(uuid4())
                previous = codec.freeze(
                    pending['snapshot'],
                    organization_id='demo',
                    job='job',
                    input_digest=digest,
                    profile='pilot',
                    suspension_id=wait_id,
                    previous_snapshot=snapshot if generation > 1 else None,
                )
                assert previous.tool_use_id == f'call-{generation}'
                if generation == 2:
                    expected = 'receipt-1' if approved else 'CONFIRMATION_FAILED'
                    assert expected in str(pending['snapshot']['data']['messages'])
            else:
                body = _invoice_completion(channel, text='Both decisions recorded.')
                expected = (
                    ['receipt-1', 'receipt-2'] if approved else ['CONFIRMATION_FAILED']
                )
                assert all(item in str(body['messages']) for item in expected)
                kind, ident, terminal = channel.receive()
                assert (kind, ident, terminal['text'].strip()) == (
                    'terminal',
                    'turn',
                    'Both decisions recorded.',
                )
        assert list(runs.iterdir()) == []


@pytest.mark.parametrize('mutation', ['interrupt', 'call', 'arguments', 'snapshot'])
def test_native_invoice_resume_rejects_changed_binding(
    invoice_assets, tmp_path, mutation
):
    import hashlib

    from marie_workflow_examples.invoice.inputs import invoice_image
    from reportlab.pdfgen.canvas import Canvas

    from deploy.firecracker.runner import FirecrackerRunner
    from deploy.firecracker.transport import Channel

    pdf = tmp_path / 'invoice.pdf'
    document = Canvas(str(pdf))
    document.drawString(45, 50, 'Invoice total 42.00')
    document.save()
    drive = invoice_image(
        pdf, hashlib.sha256(pdf.read_bytes()).hexdigest(), tmp_path / 'input.ext4'
    )
    runs = tmp_path / 'runs'
    runs.mkdir(mode=0o700)
    runner = FirecrackerRunner(
        invoice_assets / 'firecracker',
        invoice_assets / 'kernel',
        invoice_assets / 'rootfs',
        runs,
    )
    with runner.open(45, input_image=drive) as conn:
        channel = Channel(conn)
        assert channel.receive()[0] == 'ready'
        channel.send(
            'start',
            'turn',
            {'model': 'aimock', 'task': 'Publish a note.', 'durable': True},
        )
        _invoice_completion(channel, call_id='call-1', note='Approved note')
        kind, _, pending = channel.receive()
        assert kind == 'suspended'
    payload = {
        'model': 'aimock',
        'snapshot': pending['snapshot'],
        'approved': True,
        'interrupt_id': pending['interrupt_id'],
        'tool_use_id': pending['tool_use_id'],
        'name': pending['name'],
        'arguments': pending['arguments'],
    }
    if mutation == 'interrupt':
        payload['interrupt_id'] = 'foreign-interrupt'
    elif mutation == 'call':
        payload['tool_use_id'] = 'foreign-call'
    elif mutation == 'arguments':
        payload['arguments'] = {'note': 'Changed note'}
    else:
        payload['snapshot']['data']['messages'][-1]['content'][-1]['toolUse']['input'][
            'note'
        ] = 'Changed note'
    with runner.open(45, input_image=drive) as conn:
        channel = Channel(conn)
        assert channel.receive()[0] == 'ready'
        channel.send('resume', 'turn', payload)
        assert channel.receive() == ('error', 'turn', {'code': 'guest_turn_failed'})
    assert list(runs.iterdir()) == []
