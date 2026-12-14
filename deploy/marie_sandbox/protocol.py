"""Wire format shared by the scheduler adapters and the Box runtime."""

from __future__ import annotations

import json
import re
import time
from contextvars import ContextVar
from threading import Event

MAX_TEXT_BYTES = 64 * 1024
# JSON escaping can expand one control byte to six ASCII bytes.
MAX_WIRE_BYTES = 12 * MAX_TEXT_BYTES + 1024
WORKLOAD_NAME = re.compile(r'[a-z][a-z0-9_-]{0,63}')


# The HTTP service copies this context to the synchronous action handler.
plugin_stop: ContextVar[tuple[Event, float] | None] = ContextVar(
    'plugin_stop', default=None
)


def check_plugin_deadline() -> None:
    """Stop an abandoned HTTP action before starting another external operation."""
    stop = plugin_stop.get()
    if stop and (stop[0].is_set() or time.monotonic() >= stop[1]):
        raise TimeoutError('Plugin invocation cancelled')


def bounded_text(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value.encode('utf-8')) > MAX_TEXT_BYTES
    ):
        raise ValueError(
            'Scheduled execution requires nonempty UTF-8 text of at most 64 KiB'
        )
    return value


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate Box field')
    return obj


def _decode(data: bytes) -> object:
    if len(data) > MAX_WIRE_BYTES:
        raise ValueError('Oversized Box message')
    try:
        return json.loads(data.decode('utf-8'), object_pairs_hook=_unique_fields)
    except RecursionError as exc:
        raise ValueError('Excessive Box message nesting') from exc


def invocation(data: bytes, *, max_input_bytes: int = MAX_TEXT_BYTES) -> dict[str, str]:
    value = _decode(data)
    if isinstance(value, dict) and 'session' in value:
        if value.get('workload') != 'default':
            raise ValueError('Only the Marie agent supports sessions')
        bounded_text(value['session'])
    if not isinstance(value, dict) or value.keys() - {'session'} != {
        'task',
        'workload',
        'system_message',
    }:
        raise ValueError('Invalid Box invocation')
    if not isinstance(value['workload'], str) or not WORKLOAD_NAME.fullmatch(
        value['workload']
    ):
        raise ValueError('Invalid Box workload')
    for field in ('task', 'system_message'):
        bounded_text(value[field])
    if (
        len(value['task'].encode()) + len(value.get('session', '').encode())
        > max_input_bytes
    ):
        raise ValueError('Application input limit exceeded')
    return value


def result_text(data: bytes) -> str:
    value = _decode(data)
    if not isinstance(value, dict) or value.keys() != {'text'}:
        raise ValueError('Invalid Box response')
    return bounded_text(value['text'])
