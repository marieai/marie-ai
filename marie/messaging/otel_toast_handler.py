"""Export individual delivery attempts as acknowledged OTLP log records."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from opentelemetry._logs import LogRecord, SeverityNumber
from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.util.instrumentation import InstrumentationScope

from marie.messaging.events import EventMessage
from marie.messaging.toast_handler import ToastHandler
from marie.utils.types import strtobool


def _event_timestamp_to_otel_ns(raw_timestamp: int) -> int:
    value = int(raw_timestamp)
    abs_value = abs(value)
    if abs_value >= 1_000_000_000_000:
        return value * 1_000_000
    return value * 1_000_000_000


class _DeliveryLogExporter(OTLPLogExporter):
    def send_once(self, record: ReadableLogRecord) -> None:
        # Use the configured exporter channel and credentials. Its export() retries
        # internally and discards collector partial-success responses.
        reply = self._client.Export(
            request=self._translate_data([record]),
            metadata=self._headers,
            timeout=self._timeout,
        )
        if reply.partial_success.rejected_log_records:
            raise RuntimeError('OTLP collector rejected the event log')


class OTELToastHandler(ToastHandler):
    def __init__(self, config: dict | None = None, **kwargs: Any) -> None:
        config = config or {}
        endpoint = config.get('endpoint', 'http://localhost:4317')
        self._service_name = config.get('service_name', 'marie-ai')
        self._resource = Resource.create({SERVICE_NAME: self._service_name})
        self._scope = InstrumentationScope(self._service_name, '1.0.0')
        insecure = strtobool(
            config.get('insecure', not endpoint.startswith('https://'))
        )
        if endpoint.startswith('https://') and insecure:
            raise ValueError('HTTPS OTLP endpoints require TLS')
        self._exporter = _DeliveryLogExporter(
            endpoint=endpoint.removeprefix('http://').removeprefix('https://'),
            insecure=insecure,
            channel_options=(('grpc.enable_retries', 0),),
        )

    async def deliver_once(self, notification: EventMessage) -> None:
        record = ReadableLogRecord(
            self._log_record(notification), self._resource, self._scope
        )
        await asyncio.to_thread(self._exporter.send_once, record)

    def _log_record(self, msg: EventMessage) -> LogRecord:
        # Map status to severity
        severity_map = {
            "INFO": SeverityNumber.INFO,
            "WARN": SeverityNumber.WARN,
            "WARNING": SeverityNumber.WARN,
            "ERROR": SeverityNumber.ERROR,
            "FATAL": SeverityNumber.FATAL,
        }
        severity_number = severity_map.get(msg.status.upper(), SeverityNumber.INFO)
        severity_text = msg.status.upper()

        # Extract source type from URI (gateway://, job://, etc.)
        source_type = msg.source.split("://")[0] if "://" in msg.source else "unknown"

        # Build log attributes
        attributes: dict[str, Any] = {
            "event.id": msg.id,
            "event.type": msg.event,
            "event.source": msg.source,
            "event.source_type": source_type,
            "job.id": msg.jobid,
            "job.tag": msg.jobtag,
            "status": msg.status,
            "messaging.namespace": msg.api_key,
            "service.name": self._service_name,
        }

        # Flatten payload attributes
        if isinstance(msg.payload, dict):
            for key, value in msg.payload.items():
                if isinstance(value, (str, int, float, bool)):
                    attributes[f"payload.{key}"] = value
                else:
                    attributes[f"payload.{key}"] = self._safe_json_dumps(value)
        else:
            attributes["payload"] = self._safe_json_dumps(msg.payload)

        return LogRecord(
            timestamp=_event_timestamp_to_otel_ns(msg.timestamp),
            observed_timestamp=int(time.time_ns()),
            severity_text=severity_text,
            severity_number=severity_number,
            body=f"[{msg.event}] {msg.jobtag}: {self._get_message_summary(msg)}",
            attributes=attributes,
        )

    def _get_message_summary(self, msg: EventMessage) -> str:
        """Extract a summary message from the payload."""
        if isinstance(msg.payload, dict):
            for key in ("message", "msg", "description", "error", "reason"):
                if key in msg.payload:
                    return str(msg.payload[key])[:200]
            for value in msg.payload.values():
                if isinstance(value, str) and len(value) > 5:
                    return value[:200]
        return str(msg.payload)[:200] if msg.payload else ""

    def _safe_json_dumps(self, obj: Any) -> str:
        """Safely serialize object to JSON."""
        try:
            return json.dumps(obj, default=str)
        except (TypeError, ValueError):
            return str(obj)

    async def close(self) -> None:
        await asyncio.to_thread(self._exporter.shutdown)
