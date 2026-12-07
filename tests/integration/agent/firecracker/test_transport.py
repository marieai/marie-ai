from __future__ import annotations

import json
import socket
import struct

import pytest


def test_frames_are_bounded_sequenced_and_do_not_consume_the_next_frame() -> None:
    from deploy.firecracker.transport import Channel, ProtocolError

    left, right = socket.socketpair()
    with left, right:
        tx, rx = Channel(left), Channel(right)
        tx.send('start', 'turn', {'task': 'one'})
        tx.send('cancel', 'turn', {})
        assert rx.receive() == ('start', 'turn', {'task': 'one'})
        assert rx.receive() == ('cancel', 'turn', {})
        left.sendall(struct.pack('!I', 2**30))
        with pytest.raises(ProtocolError):
            rx.receive()


@pytest.mark.parametrize(
    'patch', [{'seq': 0}, {'kind': 'exec'}, {'v': True}, {'payload': []}]
)
def test_invalid_frames_fail_closed(patch: dict) -> None:
    from deploy.firecracker.transport import Channel, ProtocolError

    left, right = socket.socketpair()
    with left, right:
        frame = dict(v=1, seq=1, kind='start', id='turn', payload={})
        data = json.dumps({**frame, **patch}).encode()
        left.sendall(struct.pack('!I', len(data)) + data)
        with pytest.raises(ProtocolError):
            Channel(right).receive()
