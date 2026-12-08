"""JSON conversions for event data with PostgreSQL numeric precision."""

from __future__ import annotations

from typing import Any

import simplejson


def loads(value: str | bytes, **options: Any) -> Any:
    return simplejson.loads(value, use_decimal=True, **options)


def dumps(value: Any, **options: Any) -> str:
    return simplejson.dumps(value, use_decimal=True, **options)
