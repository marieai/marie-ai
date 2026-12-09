import uuid
from typing import Any, Optional

from marie.events.publish import emit
from marie.messaging.events import (
    ASSET_EVENTS,
    FAILURE_EVENTS,
    MARKER_EVENTS,
    SUCCESS_EVENTS,
    EventMessage,
    MarieEvent,
    MarieEventType,
)
from marie.utils.utils import current_milli_time


class Toast:
    """Publish a scoped event on the caller's database transaction."""

    notify = staticmethod(emit)

    @staticmethod
    def _status_for_event_type(ev_type: MarieEventType) -> str:
        if ev_type in FAILURE_EVENTS:
            return "FAILURE"
        if ev_type in SUCCESS_EVENTS:
            return "SUCCESS"
        return "INFO"

    @staticmethod
    def _namespace_for_event_type(ev_type: MarieEventType) -> str:
        # Coarse namespaces for routing/UX
        if ev_type == MarieEventType.ENGINE_EVENT:
            return "engine"
        if ev_type.name.startswith("RESOURCE_"):
            return "resource"
        if ev_type.name.startswith("RUN_"):
            return "run"
        if ev_type.name.startswith("STEP_"):
            return "step"
        if ev_type in ASSET_EVENTS:
            return "asset"
        return "marie"

    @staticmethod
    def marie_event_to_message(
        ev: MarieEvent,
        *,
        api_key: str = "system",
        node: Optional[str] = None,
        jobid: Optional[str] = None,
        timestamp: Optional[int] = None,
        extra_payload: Optional[dict[str, Any]] = None,
    ) -> EventMessage:
        ns = Toast._namespace_for_event_type(ev.event_type)
        dotted = ev.event_type.as_event_name()  # e.g., "run.success", "engine.event"
        event_name = f"{ns}.{dotted}" if not dotted.startswith(f"{ns}.") else dotted

        payload: dict[str, Any] = {"message": ev.message}

        source = ev.source
        es = ev.event_specific_data
        if es is not None:
            # Always include normalized metadata
            payload["metadata"] = dict(es.metadata or {})
            # Include markers for marker events
            if ev.event_type in MARKER_EVENTS:
                if es.marker_start:
                    payload["marker_start"] = es.marker_start
                if es.marker_end:
                    payload["marker_end"] = es.marker_end
            # Include error if any
            if es.error:
                try:
                    payload["error"] = es.error.to_dict()  # type: ignore[attr-defined]
                except Exception:
                    payload["error"] = str(es.error)

        if extra_payload:
            payload.update(extra_payload)

        ts = int(timestamp if timestamp is not None else current_milli_time())
        job_tag = (
            (es.marker_start if es and es.marker_start else None)
            or (node if node else None)
            or ns
        )

        return EventMessage(
            id=str(uuid.uuid4()),
            source=source,
            api_key=api_key,
            jobid=jobid or (node or ns),
            event=event_name,
            jobtag=job_tag,
            status=Toast._status_for_event_type(ev.event_type),
            timestamp=ts,
            payload=payload,
        )
