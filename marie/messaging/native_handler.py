from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from marie.messaging.events import EventMessage
from marie.messaging.toast_handler import ToastHandler


class NativeToastHandler(ToastHandler):
    """Append a JSON line and surface file errors to the delivery worker."""

    def __init__(self, filename: str, **kwargs: Any) -> None:
        self.path = Path(filename)

    async def deliver_once(self, notification: EventMessage) -> None:
        await asyncio.to_thread(self._write, notification)

    def _write(self, notification: EventMessage) -> None:
        record = {
            'ts': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'event': json.dumps(asdict(notification), ensure_ascii=False),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
