"""Authenticated guest bootstrap without a Compute Engine allocation."""

import pytest


def test_guest_pin_cannot_change() -> None:
    from deploy.marie_sandbox.gce.channel import certificate, pin

    _, original = certificate()
    _, changed = certificate()
    assert pin(original, pin(original)) == pin(original)
    with pytest.raises(ValueError):
        pin(changed, pin(original))


def test_authenticated_channel_rejects_stale_readiness(monkeypatch) -> None:
    import socket
    import time
    from concurrent.futures import ThreadPoolExecutor

    from deploy.marie_sandbox.gce import channel

    controller = channel.certificate()
    guest = channel.certificate()
    client = channel.context(controller, guest[1])
    server = channel.context(guest, controller[1], server=True)
    boot = {
        'attempt': 'a',
        'binding': {
            'organization_id': 'o',
            'target': {'contract': 'application', 'workload': 'echo'},
            'max_input_bytes': 100,
            'max_output_bytes': 100,
        },
        'expires': time.time() + 10,
    }
    seen = []

    def serve(listener, instance_id):
        conn, _ = listener.accept()
        with conn, server.wrap_socket(conn, server_side=True) as sock:
            sock.sendall(channel.ready(boot, instance_id))
            try:
                seen.append(channel._receive(sock, 100))
            except EOFError:
                return
            channel._send(sock, b'output', 100)

    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.settimeout(5)
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        monkeypatch.setattr(channel, 'PORT', listener.getsockname()[1])
        stale = pool.submit(serve, listener, 'other')
        with pytest.raises(ValueError, match='identity'):
            channel.exchange('127.0.0.1', client, boot, '1', b'sensitive')
        stale.result(timeout=5)
        assert not seen
        valid = pool.submit(serve, listener, '1')
        assert channel.exchange('127.0.0.1', client, boot, '1', b'input') == b'output'
        valid.result(timeout=5)
        assert seen == [b'input']
