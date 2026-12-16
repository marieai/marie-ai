"""Private guest controller. This module must run without importing the Marie worker."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Literal, get_args
from uuid import UUID

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .protocol import _unique_fields, binding_digest, check_plugin_deadline, plugin_stop

_MAX_META = 65536
_spent: dict[str, int] = {}
_lock = Lock()
Route = Literal['extract_t://document/extract', 'extract_executor://document/extract']
Action = Literal['marie/document-extraction:extract']
(ENTRY,) = get_args(Action)
PACKAGE, ACTION = ENTRY.split(':')
_CORRELATION = (
    'organizationId',
    'requestId',
    'attemptId',
    'inputGeneration',
    'outputId',
    'bindingDigest',
    'action',
)


def input_fields(metadata: dict, op: dict) -> list:
    """Bind the extraction source, digest and options to the scheduler claim."""
    sha = metadata.get('asset_sha256')
    if not isinstance(sha, str) or not re.fullmatch('[a-f0-9]{64}', sha):
        raise ValueError('Sandbox document requires a verified SHA256')
    uri = metadata.get('uri', metadata.get('srcUrl'))
    if (
        not isinstance(uri, str)
        or not re.fullmatch(r's3://[^/?#]+/[^?#]+', uri)
        or metadata.keys() & {'data', 'srcData', 'srcBase64', 'srcFile'}
        or ('uri' in metadata and 'srcUrl' in metadata)
    ):
        raise ValueError('Expected one stable S3 document location')
    return [
        ENTRY,
        sha,
        uri,
        op,
        {
            key: metadata.get(key)
            for key in (
                'ref_id',
                'ref_type',
                'pages',
                'parse_mode',
                'return_ocr',
                'args',
                'run_params',
                'regions',
                'mode',
                'format',
                'features',
                'queue_id',
            )
        },
    ]


def wire_limit(limit: int) -> int:
    """Allow one bounded base64 artifact and a bounded control message."""
    return 4 * ((limit + 2) // 3) + _MAX_META


def _invalid_number(value: str) -> None:
    raise ValueError('Non-finite plugin number')


def decode_object(data: bytes, limit: int) -> dict:
    """Read one UTF-8 message, rejecting duplicate fields and trailing frames."""
    if len(data) > limit:
        raise ValueError('Plugin message exceeded limit')
    try:
        value = json.loads(
            data.decode('utf-8'),
            object_pairs_hook=_unique_fields,
            parse_constant=_invalid_number,
        )
    except RecursionError as exc:
        raise ValueError('Invalid plugin message') from exc
    if not isinstance(value, dict):
        raise ValueError('Expected a plugin object')
    return value


def _canonical(value: dict) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(',', ':'), allow_nan=False
    ).encode()


def _paths() -> tuple[Path, Path, Path, Path]:
    return (
        Path(os.environ.get('MARIE_SANDBOX_PLUGIN_ROOT', '/opt/marie/plugins')),
        Path(
            os.environ.get(
                'MARIE_SANDBOX_PLUGIN_DAEMON', '/usr/local/bin/marie-plugin-daemon'
            )
        ),
        Path(os.environ.get('MARIE_SANDBOX_PLUGIN_PYTHON', '/opt/agent/bin/python')),
        Path(os.environ.get('MARIE_SANDBOX_PLUGIN_BOX', '/opt/box/box')),
    )


def _public_key() -> Ed25519PublicKey:
    return Ed25519PublicKey.from_public_bytes(
        base64.b64decode(os.environ['MARIE_SANDBOX_PLUGIN_VERIFY_KEY'], validate=True)
    )


def check_plugin(binding: dict) -> None:
    """Probe only image-owned paths. The daemon rechecks package contents before use."""
    _public_key()
    root, daemon, python, box = _paths()
    target = binding['target']
    if (
        target['contract'] != 'plugin'
        or target['entry'] != ENTRY
        or not root.is_absolute()
    ):
        raise ValueError('Unsupported plugin binding')
    executables = {daemon, python}
    for pkg in target['packages']:
        digest = pkg['digest']
        if (
            not re.fullmatch('[0-9a-f]{64}', digest)
            or not (root / f'{digest}.zip').is_file()
        ):
            raise ValueError('Missing installed plugin')
        policy = pkg.get('policy_digest')
        if pkg['policy'] == 'box':
            executables.add(box)
            if (
                not policy
                or not re.fullmatch('[0-9a-f]{64}', policy)
                or hashlib.sha256((root / f'{policy}.toml').read_bytes()).hexdigest()
                != policy
            ):
                raise ValueError('Unapproved Box policy')
        elif pkg['policy'] != 'direct' or policy is not None:
            raise ValueError('Invalid guest launch policy')
    if any(
        not p.is_absolute() or not p.is_file() or not os.access(p, os.X_OK)
        for p in executables
    ):
        raise ValueError('Missing guest runtime')


def verify_request(binding: dict, attempt_id: str, payload: bytes) -> dict:
    """Verify admission before touching a local file or a scoped object reference."""
    request = decode_object(payload, wire_limit(binding['max_input_bytes']))
    if (
        request.keys() != {'grant', 'signature', 'document'}
        or not isinstance(request['grant'], dict)
        or not isinstance(request['document'], str)
        or not isinstance(request['signature'], str)
    ):
        raise ValueError('Invalid plugin request')
    grant = request['grant']
    body = _canonical(grant)
    try:
        _public_key().verify(
            base64.b64decode(request['signature'], validate=True), body
        )
    except (InvalidSignature, TypeError) as exc:
        raise ValueError('Invalid worker grant signature') from exc
    expected = dict(
        version='plugin_request_v1',
        organizationId=binding['organization_id'],
        attemptId=attempt_id,
        audience=binding['image_digest'],
        bindingDigest=binding_digest(binding),
        packages=binding['target']['packages'],
        action=binding['target']['entry'],
        maxInputBytes=binding['max_input_bytes'],
        maxOutputBytes=binding['max_output_bytes'],
    )
    if (
        len(body) > _MAX_META - 512
        or binding['target']['contract'] != 'plugin'
        or expected['action'] != ENTRY
        or grant.keys()
        != expected.keys()
        | {
            'workerIncarnation',
            'requestId',
            'claimDigest',
            'inputDigest',
            'inputGeneration',
            'fileType',
            'outputId',
            'expiresAt',
        }
        or any(grant[k] != v for k, v in expected.items())
    ):
        raise ValueError('Grant outside authenticated attempt')
    for field in ('requestId', 'workerIncarnation', 'organizationId', 'attemptId'):
        ident = UUID(grant[field])
        if str(ident) != grant[field] or not ident.int:
            raise ValueError('Invalid plugin identity')
    now = time.time() * 1000
    if (
        type(grant['expiresAt']) is not int
        or not now < grant['expiresAt'] <= now + binding['timeout_seconds'] * 1000
        or grant['inputGeneration'] != grant['inputDigest']
        or not all(
            re.fullmatch('[0-9a-f]{64}', grant[k])
            for k in ('inputDigest', 'claimDigest')
        )
        or not re.fullmatch('[a-z0-9][a-z0-9_+-]{0,63}', grant['fileType'])
        or grant['outputId']
        != f'{grant["organizationId"]}/{attempt_id}/{grant["requestId"]}'
    ):
        raise ValueError('Expired or malformed plugin grant')
    return grant


def read_artifact(root: Path, path: str, limit: int) -> bytes:
    """Accept only a single regular child of the exact plugin output directory."""
    name = Path(path).name
    if not name or name in {'.', '..'} or path != str(root / name):
        raise ValueError('Unexpected plugin artifact path')
    parent = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError('Invalid plugin artifact')
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError('Plugin artifact changed during transfer')
        return data


def _run(root: Path, grant: dict, signature: str) -> dict:
    catalog, daemon, python, box = _paths()
    env = dict(
        PATH='/usr/local/bin:/usr/bin:/bin',
        HOME=str(root),
        MARIE_SANDBOX_PLUGIN_VERIFY_KEY=os.environ['MARIE_SANDBOX_PLUGIN_VERIFY_KEY'],
    )
    command = [
        str(daemon),
        '--attempt-v1',
        grant['organizationId'],
        grant['attemptId'],
        grant['bindingDigest'],
        str(catalog),
        str(python),
        str(box),
    ]
    signed = _canonical(
        dict(body=base64.b64encode(_canonical(grant)).decode(), signature=signature)
    )
    check_plugin_deadline()
    deadline = grant['expiresAt'] / 1000
    if deadline <= time.time():
        raise TimeoutError('Plugin grant expired')
    with subprocess.Popen(
        command,
        cwd=root,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        try:
            message: bytes | None = signed
            while True:
                check_plugin_deadline()
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError('Plugin grant expired')
                try:
                    output, _ = process.communicate(
                        message,
                        timeout=min(remaining, 0.2) if plugin_stop.get() else remaining,
                    )
                    break
                except subprocess.TimeoutExpired:
                    # communicate resumes buffered I/O. Never resend the grant.
                    message = None
        except TimeoutError:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
            raise
    if process.returncode != 0:
        raise RuntimeError('Guest plugin execution failed')
    return decode_object(output, _MAX_META)


def invoke_plugin(binding: dict, attempt_id: str, payload: bytes) -> bytes:
    """Execute the signed program once in a fresh attempt-owned daemon."""
    grant = verify_request(binding, attempt_id, payload)
    check_plugin(binding)
    request = decode_object(payload, wire_limit(grant['maxInputBytes']))
    doc = base64.b64decode(request['document'], validate=True)
    if (
        not 0 < len(doc) <= grant['maxInputBytes']
        or hashlib.sha256(doc).hexdigest() != grant['inputDigest']
    ):
        raise ValueError('Document does not match signed grant')
    with _lock:
        now = time.time() * 1000
        for attempt in list(_spent):
            if _spent[attempt] <= now:
                del _spent[attempt]
        if attempt_id in _spent or grant['expiresAt'] <= now:
            raise ValueError('Spent plugin attempt')
        _spent[attempt_id] = grant['expiresAt']
    with TemporaryDirectory(prefix='marie-plugin-', dir='/tmp') as scratch:
        root = Path(scratch)
        (root / 'input').mkdir()
        source = root / 'input' / ('document.' + grant['fileType'])
        source.write_bytes(doc)
        source.chmod(0o400)
        (root / 'input').chmod(0o500)
        output = root / 'output'
        output.mkdir()
        response = _run(root, grant, request['signature'])
        result = response['result']
        data = b''
        if result['outcome'] == 'success':
            artifact = result['artifact']
            data = read_artifact(output, artifact['path'], grant['maxOutputBytes'])
            if (
                len(data) != artifact['size_bytes']
                or hashlib.sha256(data).hexdigest() != artifact['sha256']
            ):
                raise ValueError('Plugin output differs from descriptor')
            artifact['path'] = 'document'
        elif result['outcome'] != 'not_extractable':
            raise ValueError('Invalid extraction status')
        digest = hashlib.sha256(data).hexdigest()
        receipt = {k: grant[k] for k in _CORRELATION}
        receipt.update(
            version='plugin_receipt_v1',
            status=result['outcome'],
            result=result,
            capabilities=response['capabilities'],
            outputGeneration=digest,
            length=len(data),
            digest=digest,
        )
        if (
            len(_canonical(receipt)) > _MAX_META - 64
            or time.time() * 1000 >= grant['expiresAt']
        ):
            raise ValueError('Invalid or expired terminal result')
        return _canonical(dict(receipt=receipt, data=base64.b64encode(data).decode()))
