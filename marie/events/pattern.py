"""Match CloudEvent fields and transform target inputs."""

from __future__ import annotations

import fnmatch
import ipaddress
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from marie.events.json_codec import dumps

_MISSING = object()
_TOP = {
    'id',
    'source',
    'type',
    'specversion',
    'subject',
    'data',
    'fabricgroupid',
    '$or',
}
_NUMERIC = {
    '=': operator.eq,
    '>': operator.gt,
    '>=': operator.ge,
    '<': operator.lt,
    '<=': operator.le,
}
_PATH = re.compile(r'(?:\.([A-Za-z_][\w-]*)|\[(\d{1,8})\])')
_NAME = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')
_PLACEHOLDER = re.compile(r'<([A-Za-z_][A-Za-z_0-9]*)>')


def _number(value: Any) -> bool:
    return (
        type(value) is int
        or type(value) is float
        and math.isfinite(value)
        or isinstance(value, Decimal)
        and value.is_finite()
    )


def _literal(value: Any) -> bool:
    return value is None or type(value) in (str, bool) or _number(value)


def _equal(left: Any, right: Any) -> bool:
    if _number(right):
        return _number(left) and left == right
    return type(left) is type(right) and left == right


def _compile_choice(choice: Any, path: str) -> Callable:
    if _literal(choice):
        return lambda actual: _equal(actual, choice)
    if not isinstance(choice, dict) or len(choice) != 1:
        raise ValueError(f'{path}: expected a scalar or one operator')
    op, value = next(iter(choice.items()))
    if op == 'exists' and type(value) is bool:
        return lambda actual: (actual is not _MISSING) == value
    if op in ('prefix', 'suffix', 'equals-ignore-case', 'wildcard') and isinstance(
        value, str
    ):
        if op == 'prefix':
            return lambda actual: isinstance(actual, str) and actual.startswith(value)
        if op == 'suffix':
            return lambda actual: isinstance(actual, str) and actual.endswith(value)
        if op == 'equals-ignore-case':
            lower = value.casefold()
            return lambda actual: isinstance(actual, str) and actual.casefold() == lower
        glob = value.replace('[', '[[]').replace('?', '[?]')
        match = re.compile(fnmatch.translate(glob)).match
        return lambda actual: isinstance(actual, str) and match(actual) is not None
    if op == 'anything-but':
        forbidden = value if isinstance(value, list) else [value]
        if (
            forbidden
            and len(forbidden) <= 100
            and all(
                _literal(item) or (isinstance(item, dict) and set(item) == {'prefix'})
                for item in forbidden
            )
        ):
            checks = [_compile_choice(item, path) for item in forbidden]
            return lambda actual: (
                actual is not _MISSING and not any(check(actual) for check in checks)
            )
    if (
        op == 'numeric'
        and isinstance(value, list)
        and 0 < len(value) <= 100
        and not len(value) % 2
    ):
        if all(
            isinstance(k, str) and k in _NUMERIC and _number(v)
            for k, v in zip(value[::2], value[1::2])
        ):
            pairs = [(_NUMERIC[k], v) for k, v in zip(value[::2], value[1::2])]
            return lambda actual: (
                _number(actual) and all(compare(actual, v) for compare, v in pairs)
            )
    if op == 'cidr' and isinstance(value, str):
        try:
            network = ipaddress.ip_network(value)
        except ValueError as exc:
            raise ValueError(f'{path}: invalid CIDR') from exc

        def within(actual: Any) -> bool:
            if not isinstance(actual, str):
                return False
            try:
                return ipaddress.ip_address(actual) in network
            except ValueError:
                return False

        return within
    raise ValueError(f'{path}: invalid {op} operator')


@dataclass(frozen=True)
class Pattern:
    first_mismatch: Callable[[dict], str | None]

    def __call__(self, event: dict) -> bool:
        return self.first_mismatch(event) is None


def compile_pattern(pattern: dict) -> Pattern:
    """Compile AND-ed fields, OR-ed leaves and nested branches, reporting JSON paths."""
    alternatives = 0

    def node(fields: dict, path: str, depth: int, top: bool) -> Callable:
        nonlocal alternatives
        if not isinstance(fields, dict) or depth > 5:
            raise ValueError(f'{path}: expected an object with at most five levels')
        checks = []
        for key, values in fields.items():
            field_path = f'{path}.{key}'
            if not isinstance(key, str) or (top and key not in _TOP):
                raise ValueError(f'{field_path}: unsupported field')
            if key == '$or':
                if not isinstance(values, list) or not 1 <= len(values) <= 100:
                    raise ValueError(
                        f'{field_path}: expected a nonempty list of branches'
                    )
                alternatives += len(values)
                branches = [node(branch, path, depth + 1, top) for branch in values]

                def check_branches(obj, branches=branches, failure=field_path):
                    return (
                        None
                        if any(branch(obj) is None for branch in branches)
                        else failure
                    )

                checks.append(check_branches)
            elif isinstance(values, dict):
                nested = node(values, field_path, depth + 1, False)

                def check_nested(obj, name=key, test=nested, failure=field_path):
                    value = (
                        obj.get(name, _MISSING) if isinstance(obj, dict) else _MISSING
                    )
                    if isinstance(value, list):
                        return (
                            None
                            if any(test(item) is None for item in value)
                            else failure
                        )
                    return test(value)

                checks.append(check_nested)
            else:
                if not isinstance(values, list) or not values:
                    raise ValueError(
                        f'{field_path}: expected a nonempty list of alternatives'
                    )
                alternatives += len(values)
                choices = [_compile_choice(value, field_path) for value in values]
                exists = any(
                    isinstance(v, dict) and v.get('exists') is True for v in values
                )

                def check_leaf(
                    obj, name=key, choices=choices, exists=exists, failure=field_path
                ):
                    value = (
                        obj.get(name, _MISSING) if isinstance(obj, dict) else _MISSING
                    )
                    if top and name == 'subject' and value is None:
                        value = _MISSING
                    if exists and value is not _MISSING:
                        return None
                    members = value if isinstance(value, list) else (value,)
                    return (
                        None
                        if any(test(item) for item in members for test in choices)
                        else failure
                    )

                checks.append(check_leaf)
            if alternatives > 100:
                raise ValueError(f'{field_path}: pattern exceeds 100 alternatives')

        def fails(obj: Any) -> str | None:
            for check in checks:
                mismatch = check(obj)
                if mismatch is not None:
                    return mismatch
            return None

        return fails

    return Pattern(node(pattern, '$', 1, True))


def _segments(path: str) -> list[str | int]:
    if not isinstance(path, str) or not path.startswith('$') or len(path) > 512:
        raise ValueError('Expected a JSON path starting with $')
    result = []
    offset = 1
    while offset < len(path):
        token = _PATH.match(path, offset)
        if token is None:
            raise ValueError(f'Invalid JSON path: {path}')
        name, index = token.groups()
        result.append(int(index) if index is not None else name)
        offset = token.end()
    return result


def _select(event: Any, path: str) -> Any:
    for key in _segments(path):
        if isinstance(key, int) and isinstance(event, list) and key < len(event):
            event = event[key]
        elif isinstance(key, str) and isinstance(event, dict):
            event = event.get(key)
        else:
            return None
    return event


def _template(obj: Any, variables: dict) -> Any:
    if isinstance(obj, list):
        return [_template(value, variables) for value in obj]
    if isinstance(obj, dict):
        return {key: _template(value, variables) for key, value in obj.items()}
    if not isinstance(obj, str):
        return obj
    exact = _PLACEHOLDER.fullmatch(obj)

    def lookup(match: re.Match) -> Any:
        if match[1] not in variables:
            raise ValueError(f'Unknown input placeholder: {match[1]}')
        return variables[match[1]]

    def stringify(match: re.Match) -> str:
        result = lookup(match)
        return (
            result if isinstance(result, str) else dumps(result, separators=(',', ':'))
        )

    return lookup(exact) if exact else _PLACEHOLDER.sub(stringify, obj)


def validate_mapping(target: dict) -> None:
    modes = (
        'input' in target,
        'input_path' in target,
        'input_paths' in target or 'input_template' in target,
    )
    if sum(modes) > 1:
        raise ValueError('Specify one input mapping mode per target')
    if modes[1]:
        _segments(target['input_path'])
    if modes[2]:
        paths = target.get('input_paths')
        if (
            not isinstance(paths, dict)
            or len(paths) > 100
            or 'input_template' not in target
        ):
            raise ValueError('input_paths and input_template must be supplied together')
        for name, path in paths.items():
            if not _NAME.fullmatch(name):
                raise ValueError(f'Invalid input variable: {name}')
            _segments(path)
        _template(target['input_template'], dict.fromkeys(paths))


def transform_input(target: dict, event: dict) -> Any:
    """Return the event, a JSON subtree, a constant or a typed template result."""
    if 'input' in target:
        return target['input']
    if 'input_path' in target:
        return _select(event, target['input_path'])
    if 'input_paths' in target:
        values = {
            name: _select(event, path) for name, path in target['input_paths'].items()
        }
        return _template(target['input_template'], values)
    return event
