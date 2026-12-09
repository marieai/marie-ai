"""Decode structured CloudEvents without changing the producer's JSON numbers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from rfc3986_validator import validate_rfc3986

MAX_SOURCE_BYTES = 2048
MAX_ID_BYTES = 512
MAX_EVENT_BYTES = 256 * 1024
MAX_BATCH = 100
MAX_REQUEST_BYTES = MAX_BATCH * (MAX_EVENT_BYTES + 1) + 2
SINGLE_TYPE = 'application/cloudevents+json'
BATCH_TYPE = 'application/cloudevents-batch+json'
_TOKEN = r"[!#$%&'*+.^_`|~\w-]+"
_MEDIA = re.compile(
    rf'({_TOKEN})/({_TOKEN})(?:\s*;\s*{_TOKEN}\s*=\s*(?:{_TOKEN}|"(?:[^"\\\r\n]|\\.)*"))*',
    re.ASCII,
)
_TIME = re.compile(
    r'\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-](?:[01]\d|2[0-3]):[0-5]\d)',
    re.ASCII,
)
_SPACE = re.compile(r'[ \t\n\r]*')
_UUID_TEXT = r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'
_JOB_SOURCE = re.compile(rf'urn:marie:job:{_UUID_TEXT}')
_REQUIRED = frozenset(('specversion', 'source', 'type', 'id'))
_CONTEXT = _REQUIRED | {'subject', 'time', 'dataschema', 'datacontenttype'}


class InvalidEvent(ValueError):
    """An invalid CloudEvents frame or event member."""


@dataclass(frozen=True)
class Entry:
    envelope: dict[str, Any]
    wire: str
    error: str | None = None


class _Object(dict):
    """Remember duplicate keys until the containing batch member is validated."""

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        super().__init__(pairs)
        self.duplicate = len(self) != len(pairs)


def _reject_constant(_: str) -> None:
    raise InvalidEvent('Invalid JSON number')


_DECODER = json.JSONDecoder(
    parse_float=Decimal, object_pairs_hook=_Object, parse_constant=_reject_constant
)


def is_job_event_source(value: str) -> bool:
    return _JOB_SOURCE.fullmatch(value.lower()) is not None


def is_runtime_event_source(value: str) -> bool:
    """Identify source namespaces reserved for authenticated runtime facts."""
    return is_job_event_source(value) or value.lower().startswith(
        ('urn:marie:review:', 'urn:marie:suspension:', 'urn:marie:timer:')
    )


def valid_uri(value: str, *, absolute: bool = False) -> bool:
    return bool(
        value and validate_rfc3986(value, rule='URI' if absolute else 'URI_reference')
    )


def valid_source_uri(value: object, *, absolute: bool = False) -> bool:
    # RFC 3986 URIs are ASCII, including percent-encoded octets.
    return (
        isinstance(value, str)
        and value.isascii()
        and len(value) <= MAX_SOURCE_BYTES
        and valid_uri(value, absolute=absolute)
    )


def validate_event_identity(source: str, occurrence_id: str) -> None:
    """Check the natural key used by publish receipts and suspension wakes."""
    if not valid_source_uri(source):
        raise InvalidEvent(
            f'source must be a URI-reference of at most {MAX_SOURCE_BYTES} bytes'
        )
    if not occurrence_id or len(occurrence_id.encode('utf-8')) > MAX_ID_BYTES:
        raise InvalidEvent(f'id must contain 1 to {MAX_ID_BYTES} UTF-8 bytes')


def _check_value(value: Any) -> None:
    if isinstance(value, _Object) and value.duplicate:
        raise InvalidEvent('Duplicate JSON member')
    if isinstance(value, dict):
        for key, item in value.items():
            _check_value(key)
            _check_value(item)
    elif isinstance(value, list):
        for item in value:
            _check_value(item)
    elif isinstance(value, str):
        if '\x00' in value:
            raise InvalidEvent('NUL is unsupported in JSONB')
        try:
            value.encode('utf-8')
        except UnicodeEncodeError as error:
            raise InvalidEvent('Invalid Unicode string') from error
    elif isinstance(value, Decimal):
        if value.adjusted() >= 131072 or value.as_tuple().exponent < -16383:
            raise InvalidEvent('Number outside PostgreSQL JSONB range')


def _check_context_string(value: str) -> None:
    if any(
        ord(c) < 32
        or 127 <= ord(c) <= 159
        or 0xFDD0 <= ord(c) <= 0xFDEF
        or (ord(c) & 0xFFFF) >= 0xFFFE
        for c in value
    ):
        raise InvalidEvent('Invalid character in context attribute')


def _validate(event: Any) -> None:
    if not isinstance(event, dict):
        raise InvalidEvent('A CloudEvent must be an object')
    _check_value(event)
    if event.get('specversion') != '1.0':
        raise InvalidEvent('Expected specversion 1.0')
    if not all(isinstance(event.get(k), str) and event[k] for k in _REQUIRED):
        raise InvalidEvent('source, type and id must be nonempty strings')
    validate_event_identity(event['source'], event['id'])
    if 'data_base64' in event or (
        'data' in event and not isinstance(event['data'], dict)
    ):
        raise InvalidEvent('Only object-valued or absent data is supported')
    for name, value in event.items():
        if name == 'data':
            continue
        if not re.fullmatch(r'[a-z0-9]+', name):
            raise InvalidEvent('Invalid context attribute name')
        if value is None:
            continue
        if isinstance(value, str):
            _check_context_string(value)
        if name in _CONTEXT:
            if not isinstance(value, str) or not value:
                raise InvalidEvent(f'{name} must be a nonempty string')
        elif not isinstance(value, (str, bool, int)) or (
            isinstance(value, int) and not -(2**31) <= value < 2**31
        ):
            raise InvalidEvent('Invalid extension value')
    if event.get('correlationid') is not None and not isinstance(
        event['correlationid'], str
    ):
        raise InvalidEvent('correlationid must be a string')
    if event.get('dataschema') and not valid_uri(event['dataschema'], absolute=True):
        raise InvalidEvent('dataschema must be an absolute URI')
    if timestamp := event.get('time'):
        try:
            if not _TIME.fullmatch(timestamp):
                raise ValueError
            datetime.fromisoformat(timestamp.upper())
        except ValueError as error:
            raise InvalidEvent('Invalid RFC 3339 timestamp') from error
    if content_type := event.get('datacontenttype'):
        media = _MEDIA.fullmatch(content_type)
        if not media or (
            'data' in event
            and not (media[2].lower() == 'json' or media[2].lower().endswith('+json'))
        ):
            raise InvalidEvent('Invalid data content type')


def decode_entries(raw: bytes, *, batch: bool) -> list[Entry]:
    """Preserve input order, original numeric literals and per-member errors."""
    try:
        text = raw.decode('utf-8')
        start = _SPACE.match(text).end()
        if batch:
            if text[start : start + 1] != '[':
                raise InvalidEvent('Expected a JSON batch array')
            start = _SPACE.match(text, start + 1).end()
        entries = []
        while True:
            value, end = _DECODER.raw_decode(text, start)
            wire = text[start:end]
            error = None
            try:
                if len(wire.encode('utf-8')) > MAX_EVENT_BYTES:
                    raise InvalidEvent('Event exceeds 256 KiB')
                _validate(value)
            except (InvalidEvent, RecursionError) as exc:
                error = str(exc)
            entries.append(Entry(value if isinstance(value, dict) else {}, wire, error))
            if len(entries) > MAX_BATCH:
                raise InvalidEvent('Batch exceeds 100 entries')
            start = _SPACE.match(text, end).end()
            if not batch:
                break
            token = text[start : start + 1]
            if token == ']':
                start = _SPACE.match(text, start + 1).end()
                break
            if token != ',':
                raise InvalidEvent('Invalid JSON batch')
            start = _SPACE.match(text, start + 1).end()
        if start != len(text):
            raise InvalidEvent('Unexpected trailing JSON')
        return entries
    except InvalidEvent:
        raise
    except (ValueError, RecursionError) as error:
        raise InvalidEvent('Invalid JSON framing or value') from error
