"""Wire format shared by the scheduler adapters and the Box runtime."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from contextvars import ContextVar
from threading import Event

from .tool_contract import validate_descriptors
from .workload_contract import MAX_TEXT_BYTES, OutputFormat, contract_for

# JSON escaping can expand one control byte to six ASCII bytes.
MAX_WIRE_BYTES = 12 * MAX_TEXT_BYTES + 1024
MAX_JSON_BYTES = 1024 * 1024
WORKLOAD_NAME = re.compile(r'[a-z][a-z0-9_-]{0,63}')


# The HTTP service copies this context to the synchronous action handler.
plugin_stop: ContextVar[tuple[Event, float] | None] = ContextVar(
    'plugin_stop', default=None
)


def binding_digest(binding: dict) -> str:
    """Compute the digest shared by scheduler admission and guest verification."""
    payload = json.dumps(
        binding, sort_keys=True, separators=(',', ':'), allow_nan=False
    )
    # Existing signed grants include this domain separator in their digest.
    return hashlib.sha256(b'attempt_v1\0' + payload.encode()).hexdigest()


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


def _invalid_number(value: str) -> None:
    raise ValueError(f'Invalid JSON number: {value}')


def decode_json(
    data: bytes,
    limit: int = MAX_WIRE_BYTES,
    *,
    parse_float: Callable[[str], float] = float,
    parse_int: Callable[[str], int] = int,
) -> object:
    """Decode a bounded UTF-8 JSON message and reject duplicate fields."""
    if len(data) > limit:
        raise ValueError('Oversized Box message')
    try:
        return json.loads(
            data.decode('utf-8'),
            object_pairs_hook=_unique_fields,
            parse_constant=_invalid_number,
            parse_float=parse_float,
            parse_int=parse_int,
        )
    except RecursionError as exc:
        raise ValueError('Excessive Box message nesting') from exc


def invocation(
    data: bytes,
    *,
    max_input_bytes: int = MAX_TEXT_BYTES,
    workload: str | None = None,
    configured_output: OutputFormat | None = None,
) -> dict:
    contract = contract_for(workload)
    limit = (
        min(contract.max_input_bytes, max_input_bytes)
        if contract.payload_field
        else MAX_WIRE_BYTES
    )
    value = decode_json(data, limit)
    if configured_output == 'json':
        # Older guests reject this wire field before launching a text-only handler.
        if not isinstance(value, dict) or value.pop('output_format', None) != 'json':
            raise ValueError('Application output format does not match its binding')
    if contract.payload_field:
        required = {'workload', 'task', 'system_message', contract.payload_field}
        if contract.model:
            required.add('model')
        if (
            not isinstance(value, dict)
            or value.keys() != required
            or value['workload'] != workload
            or not isinstance(value[contract.payload_field], dict)
        ):
            raise ValueError('Invalid structured application invocation')
        bounded_text(value['task'])
        bounded_text(value['system_message'])
        if contract.model:
            model_name(value['model'])
        return value
    if not isinstance(value, dict) or value.keys() - {
        'session',
        'selected_skill',
        'model',
        'tools',
        'continuation',
        'participant',
    } != {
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
    declared = contract_for(value['workload'])
    if 'selected_skill' in value:
        name = value['selected_skill']
        if (
            declared.binding_kind != 'repository_agent'
            or not isinstance(name, str)
            or not 1 <= len(name) <= 64
            or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name)
        ):
            raise ValueError('Invalid saved skill selection')
    if 'tools' in value:
        if declared.binding_kind != 'repository_agent':
            raise ValueError('Only saved agents accept granted tools')
        validate_descriptors(value['tools'])
    if 'participant' in value:
        participant = value['participant']
        if (
            'tools' not in value
            or not isinstance(participant, dict)
            or participant.get('parallel', 'no') not in ('yes', 'no')
            or participant.keys() - {'parallel'}
            != {'agent_id', 'manifest_digest', 'visit'}
            or not all(isinstance(v, str) for v in participant.values())
        ):
            raise ValueError('Invalid specialist participant')
    if 'continuation' in value:
        resume = value['continuation']
        if (
            not isinstance(resume, dict)
            or not (
                (
                    any(t.get('requireApproval') for t in value.get('tools', []))
                    and resume.keys() == {'snapshot', 'interruptId', 'approved'}
                    and type(resume['approved']) is bool
                )
                or (
                    'participant' in value
                    and resume.keys() == {'snapshot', 'interruptId', 'evidence'}
                    and bounded_text(resume['evidence'])
                )
            )
            or not isinstance(resume['snapshot'], dict)
            or not isinstance(resume['interruptId'], str)
        ):
            raise ValueError('Invalid tool review continuation')
    if 'session' in value:
        if not declared.session:
            raise ValueError('Only the Marie agent supports sessions')
        bounded_text(value['session'])
    if 'model' in value:
        if not declared.model or declared.payload_field:
            raise ValueError('Only the Marie agent accepts a model')
        model_name(value['model'])
    for field in ('task', 'system_message'):
        bounded_text(value[field])
    if (
        len(value['task'].encode()) + len(value.get('session', '').encode())
        > max_input_bytes
    ):
        raise ValueError('Application input limit exceeded')
    return value


def result_text(data: bytes) -> str:
    value = decode_json(data)
    if not isinstance(value, dict) or value.keys() != {'text'}:
        raise ValueError('Invalid Box response')
    return bounded_text(value['text'])


def output_format(workload: str, configured: OutputFormat | None) -> OutputFormat:
    """Read the admitted format, including bindings recorded before it was explicit."""
    if configured is not None:
        return configured
    return contract_for(workload).required_output or 'text'


def application_result(
    data: bytes, result_format: OutputFormat, limit: int
) -> str | dict:
    """Decode a guest result according to its admitted wire format."""
    if result_format == 'json':
        result = decode_json(data, min(limit, MAX_JSON_BYTES))
        if not isinstance(result, dict):
            raise ValueError('Expected a JSON object from the workload')
        return result
    text = result_text(data)
    if len(text.encode()) > limit:
        raise ValueError('Sandbox result exceeds binding')
    return text


def wire_limit(binding: dict, direction: str) -> int:
    """Bound the encoded request or response before reading it from a guest."""
    size = binding[f'max_{direction}_bytes']
    target = binding['target']
    if target['contract'] == 'repository_agent':
        return MAX_WIRE_BYTES
    if target['contract'] == 'application':
        contract = contract_for(target['workload'])
        if direction == 'input' and contract.payload_field:
            return min(size, contract.max_input_bytes)
        if (
            direction == 'output'
            and output_format(target['workload'], target.get('output_format')) == 'json'
        ):
            return min(size, MAX_JSON_BYTES)
        return MAX_WIRE_BYTES
    return min(4 * ((size + 2) // 3) + 65536, 64 << 20)
