"""Single-use mTLS channel for a private Compute Engine guest."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import ssl
import struct
import time
from datetime import UTC, datetime, timedelta
from urllib.request import ProxyHandler, Request, build_opener

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from ..protocol import MAX_WIRE_BYTES

PORT = 9443


def certificate() -> tuple[bytes, str]:
    """Generate a short-lived self-signed certificate for one endpoint only."""
    private = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, 'marie.invalid')])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(seconds=30))
        .not_valid_after(now + timedelta(minutes=6))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName('marie.invalid')]), critical=False
        )
        .sign(private, hashes.SHA256())
    )
    return private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ), cert.public_bytes(serialization.Encoding.PEM).decode()


def pin(cert: str, expected: str | None = None) -> str:
    """Reject a second certificate even when the peer changes metadata."""
    value = x509.load_pem_x509_certificate(cert.encode())
    if value.public_bytes(serialization.Encoding.PEM).decode() != cert:
        raise ValueError('Expected a single public certificate')
    digest = value.fingerprint(hashes.SHA256()).hex()
    if expected is not None and digest != expected:
        raise ValueError('Guest certificate changed')
    return digest


def context(
    pair: tuple[bytes, str], peer: str, *, server: bool = False
) -> ssl.SSLContext:
    pin(peer)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cadata=peer)
    with os.fdopen(os.memfd_create('tls'), 'wb') as mem:
        mem.write(pair[1].encode() + pair[0])
        mem.flush()
        ctx.load_cert_chain(f'/proc/self/fd/{mem.fileno()}')
    return ctx


def ready(boot: dict, instance_id: str) -> bytes:
    """Bind the installed handler, expiry, attempt and worker to numeric VM identity."""
    if time.time() >= boot['expires']:
        raise TimeoutError('Guest grant expired')
    return hashlib.sha256(
        json.dumps([boot, instance_id], sort_keys=True, separators=(',', ':')).encode()
    ).digest()


def _limit(binding: dict, direction: str) -> int:
    if binding['target']['contract'] == 'application':
        return MAX_WIRE_BYTES
    return min(4 * ((binding[f'max_{direction}_bytes'] + 2) // 3) + 65536, 64 << 20)


def _send(sock: ssl.SSLSocket, data: bytes, limit: int) -> None:
    if not 0 < len(data) <= limit:
        raise ValueError('Invalid channel payload size')
    sock.sendall(struct.pack('!I', len(data)) + data)


def _read(sock: ssl.SSLSocket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(min(65536, size - len(buf)))
        if not chunk:
            raise EOFError('Guest channel closed')
        buf.extend(chunk)
    return bytes(buf)


def _receive(sock: ssl.SSLSocket, limit: int) -> bytes:
    (size,) = struct.unpack('!I', _read(sock, 4))
    if not 0 < size <= limit:
        raise ValueError('Invalid channel payload size')
    return _read(sock, size)


def exchange(
    address: str, ctx: ssl.SSLContext, boot: dict, instance_id: str, payload: bytes
) -> bytes:
    """Transfer input only after a successful TLS handshake and matching readiness."""
    with socket.create_connection((address, PORT), timeout=5) as tcp:
        with ctx.wrap_socket(tcp, server_hostname='marie.invalid') as sock:
            if _read(sock, 32) != ready(boot, instance_id):
                raise ValueError('Guest identity mismatch')
            sock.settimeout(boot['expires'] - time.time())
            _send(sock, payload, _limit(boot['binding'], 'input'))
            return _receive(sock, _limit(boot['binding'], 'output'))


def _metadata(path: str, value: bytes | None = None) -> bytes:
    request = Request(
        'http://metadata.google.internal/computeMetadata/v1/instance/' + path,
        method='GET' if value is None else 'PUT',
        data=value,
        headers={'Metadata-Flavor': 'Google'},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=5) as response:
        return response.read(65536)


def main() -> None:
    """Publish a public bootstrap pin, serve a single authenticated turn, then exit."""
    from ..guest import check_handler, invoke_handler

    instance_id = _metadata('id').decode()
    boot = json.loads(_metadata('attributes/marie-boot'))
    check_handler(boot['binding'])
    pair = certificate()
    ctx = context(pair, boot['controller'], server=True)
    with socket.socket() as listener:
        listener.bind(('', PORT))
        listener.listen(1)
        listener.settimeout(boot['expires'] - time.time())
        _metadata('guest-attributes/marie/tls', pair[1].encode())
        conn, _ = listener.accept()
    with conn:
        conn.settimeout(boot['expires'] - time.time())
        with ctx.wrap_socket(conn, server_side=True) as sock:
            sock.sendall(ready(boot, instance_id))
            payload = _receive(sock, _limit(boot['binding'], 'input'))
            ready(boot, instance_id)
            result = invoke_handler(boot['binding'], boot['attempt'], payload)
            _send(sock, result, _limit(boot['binding'], 'output'))


if __name__ == '__main__':
    main()
