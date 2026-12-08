"""Run with MARIE_FIRECRACKER_ASSETS pointing to a built x86_64 guest profile."""

from __future__ import annotations

import os
from pathlib import Path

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
            tenant='demo',
            job='job',
            input_digest=digest,
            profile='pilot',
        )
        restored = codec.restore(proposal.checkpoint, 'demo', 'job', digest, 'pilot')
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
