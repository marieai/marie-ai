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
# Invoice inputs carry a verified 8 MiB PDF (base64) or a native checkpoint.
INVOICE_INPUT_BYTES = 12 * 1024 * 1024
INVOICE_OUTPUT_BYTES = 1024 * 1024
INVOICE_FIELDS = frozenset(
    {'document_id', 'document_revision', 'input_path', 'input_sha256'}
)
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


def model_name(value: object) -> str:
    """Validate an inference model identifier supplied by an agent."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 255
        or value != value.strip()
        or not value.isprintable()
    ):
        raise ValueError('Expected a nonempty agent model ID of at most 255 characters')
    return value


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


def _decode(data: bytes, limit: int = MAX_WIRE_BYTES) -> object:
    if len(data) > limit:
        raise ValueError('Oversized Box message')
    try:
        return json.loads(data.decode('utf-8'), object_pairs_hook=_unique_fields)
    except RecursionError as exc:
        raise ValueError('Excessive Box message nesting') from exc


def invocation(
    data: bytes, *, max_input_bytes: int = MAX_TEXT_BYTES, workload: str | None = None
) -> dict:
    if workload == 'invoice':
        value = _decode(data, min(INVOICE_INPUT_BYTES, max_input_bytes))
        if (
            not isinstance(value, dict)
            or value.keys()
            != {'workload', 'task', 'system_message', 'model', 'invoice'}
            or value['workload'] != workload
            or not isinstance(value['invoice'], dict)
        ):
            raise ValueError('Invalid invoice invocation')
        bounded_text(value['task'])
        bounded_text(value['system_message'])
        model_name(value['model'])
        return value
    value = _decode(data)
    if isinstance(value, dict) and 'session' in value:
        if value.get('workload') != 'default':
            raise ValueError('Only the Marie agent supports sessions')
        bounded_text(value['session'])
    if isinstance(value, dict) and 'model' in value:
        if value.get('workload') != 'default':
            raise ValueError('Only the Marie agent accepts a model')
        model_name(value['model'])
    if not isinstance(value, dict) or value.keys() - {'session', 'model'} != {
        'task',
        'workload',
        'system_message',
    }:
        raise ValueError('Invalid Box invocation')
    if workload is not None and value['workload'] != workload:
        raise ValueError('Application request outside binding')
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


def application_result(data: bytes, workload: str, limit: int) -> str | dict:
    """Read one result within the selected workload's output allowance."""
    if workload == 'invoice':
        result = _decode(data, min(limit, INVOICE_OUTPUT_BYTES))
        if not isinstance(result, dict):
            raise ValueError('Expected an invoice review result')
        return result
    text = result_text(data)
    if len(text.encode()) > limit:
        raise ValueError('Sandbox result exceeds binding')
    return text


def wire_limit(binding: dict, direction: str) -> int:
    """Bound the encoded request or response before reading it from a guest."""
    size = binding[f'max_{direction}_bytes']
    target = binding['target']
    if target.get('workload') == 'invoice':
        return min(
            size, INVOICE_INPUT_BYTES if direction == 'input' else INVOICE_OUTPUT_BYTES
        )
    if target['contract'] == 'application':
        return MAX_WIRE_BYTES
    return min(4 * ((size + 2) // 3) + 65536, 64 << 20)
