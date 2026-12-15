"""The model settings and closed JSON Schema subset admitted by saved agent packages."""

from __future__ import annotations

import json
import re

_IDENTIFIER = re.compile(r'[A-Za-z0-9_-]{1,64}')
_INVALID_JSON_TEXT = re.compile(r'[\x00\ud800-\udfff]')
_TYPES = ('object', 'array', 'string', 'number', 'integer', 'boolean')
_LEVELS = ('low', 'medium', 'high')


def _identifier(value: object) -> bool:
    return isinstance(value, str) and _IDENTIFIER.fullmatch(value) is not None


def valid_json_text(value: object) -> bool:
    """Accept Unicode scalar strings that PostgreSQL JSONB can store."""
    return isinstance(value, str) and _INVALID_JSON_TEXT.search(value) is None


def _validate_node(node: object, depth: int) -> int:
    if not isinstance(node, dict) or depth > 5:
        raise ValueError('Invalid output schema node or depth')
    kind = node.get('type')
    nullable = isinstance(kind, list)
    if nullable:
        if depth == 1 or len(kind) != 2 or kind.count('null') != 1:
            raise ValueError('Invalid nullable output type')
        kind = next(t for t in kind if t != 'null')
    if kind not in _TYPES or (depth == 1 and kind != 'object'):
        raise ValueError('Invalid output schema type')
    allowed = {'type', 'title', 'description'}
    if any(not valid_json_text(node[k]) for k in ('title', 'description') if k in node):
        raise ValueError('Invalid output schema annotation')
    count = 0
    if kind == 'object':
        allowed.update(('properties', 'additionalProperties', 'required'))
        props, required = node.get('properties'), node.get('required')
        if (
            not isinstance(props, dict)
            or len(props) > 100
            or not all(_identifier(key) for key in props)
            or not isinstance(required, list)
            or len(required) != len(props)
            or not all(_identifier(key) for key in required)
            or set(required) != props.keys()
            or node.get('additionalProperties') is not False
        ):
            raise ValueError('Expected a closed object with all properties required')
        count = len(props) + sum(
            _validate_node(child, depth + 1) for child in props.values()
        )
    elif kind == 'array':
        allowed.add('items')
        count = _validate_node(node.get('items'), depth + 1)
    elif kind == 'string' and 'enum' in node:
        allowed.add('enum')
        values = node['enum']
        if (
            not isinstance(values, list)
            or not 1 <= len(values) <= 100
            or values.count(None) != int(nullable)
            or len(values) <= int(nullable)
            or not all(valid_json_text(value) for value in values if value is not None)
            or len(set(values)) != len(values)
        ):
            raise ValueError('Invalid output schema enum')
    if node.keys() - allowed or count > 100:
        raise ValueError('Unsupported output schema keyword or property count')
    return count


def model_selection(manifest: dict) -> dict:
    """Read the signed settings, supplying the historical text contract for old wheels."""
    settings = manifest.get('modelSettings', {})
    if not isinstance(settings, dict) or settings.keys() - {
        'reasoningEffort',
        'verbosity',
        'temperature',
    }:
        raise ValueError('Unsupported model settings')
    if any(
        settings[k] not in _LEVELS
        for k in ('reasoningEffort', 'verbosity')
        if k in settings
    ):
        raise ValueError('Unsupported model tuning level')
    if 'temperature' in settings:
        value = settings['temperature']
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise ValueError('Invalid model temperature')
    output = manifest.get('output', 'text')
    if output != 'text':
        if (
            not isinstance(output, dict)
            or output.keys() != {'name', 'schema'}
            or not _identifier(output['name'])
        ):
            raise ValueError('Invalid named output contract')
        _validate_node(output['schema'], depth=1)
        encoded = json.dumps(
            output['schema'], ensure_ascii=False, separators=(',', ':')
        ).encode()
        if len(encoded) > 12 * 1024:
            raise ValueError('Output schema exceeds 12 KiB')
    return {'modelId': manifest['modelId'], 'modelSettings': settings, 'output': output}
