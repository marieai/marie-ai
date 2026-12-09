"""
gRPC Event Broker with RAMEN-inspired features.

Provides:
- Per-topic ring buffers for replay
- At-least-once delivery with acknowledgment tracking
- Connection multiplexing (multiple subscriptions per connection)
- Backpressure signaling
"""

import asyncio
import logging
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Optional, Set

from marie.auth.api_key_manager import APIKeyManager
from marie.events.access import EventGrant, resolve_event_grant
from marie.messaging.events import EventMessage
from marie.utils.utils import current_milli_time

logger = logging.getLogger(__name__)


@dataclass
class StoredEvent:
    """Event stored in ring buffer."""

    sequence_num: int
    event: EventMessage


@dataclass
class InFlightEvent:
    """Event awaiting acknowledgment."""

    ack_id: str
    subscription_id: str
    topic: str
    sequence_num: int
    event: EventMessage
    sent_at: float
    delivery_attempt: int = 1


@dataclass
class TopicState:
    """Per-topic state with ring buffer and sequence tracking."""

    next_seq: int = 1
    events: Deque[StoredEvent] = field(default_factory=lambda: deque(maxlen=200))


@dataclass
class SubscriptionState:
    """Per-subscription tracking."""

    subscription_id: str
    connection_id: str
    topics: Set[str]
    events: Set[str]  # Event name filters (empty = all)
    filter_config: Dict[str, Any]
    # Candidate selection only. Outbound writes always resolve current read access.
    grant: EventGrant | None = field(default=None, repr=False)
    last_acked_seq: Dict[str, int] = field(default_factory=dict)  # Per-topic
    pending_ack: Dict[str, InFlightEvent] = field(default_factory=dict)
    pressure_event: EventMessage | None = field(default=None, repr=False)


@dataclass
class ConnectionState:
    """Per-connection state with event queue."""

    connection_id: str
    api_key: str | None = field(default=None, repr=False)
    subscriptions: Dict[str, SubscriptionState] = field(default_factory=dict)
    event_queue: asyncio.Queue = field(
        default_factory=lambda: asyncio.Queue(maxsize=1024)
    )
    last_heartbeat: float = field(default_factory=time.monotonic)


@dataclass
class EventEnvelope:
    """Event envelope for delivery."""

    ack_id: str
    subscription_id: str
    topic: str
    sequence_num: int
    event: EventMessage
    delivery_attempt: int = 1


@dataclass
class BackpressureSignal:
    """Backpressure signal to client."""

    subscription_id: str
    recommended_delay_ms: int
    pending_events: int


class GrpcEventBroker:
    """
    Event broker with RAMEN-inspired features:
    - Per-topic ring buffers for replay
    - At-least-once delivery with ack tracking
    - Connection multiplexing
    - Backpressure signaling
    """

    def __init__(
        self,
        replay_size: int = 200,
        max_in_flight: int = 100,
        ack_timeout_s: float = 30.0,
        heartbeat_interval_s: float = 15.0,
        redelivery_delay_s: float = 5.0,
        redelivery_check_interval_s: float = 1.0,
        backpressure_threshold_pct: int = 80,
        max_redelivery_attempts: int = 5,
    ):
        self._replay_size = replay_size
        self._max_in_flight = max_in_flight
        self._ack_timeout_s = ack_timeout_s
        self._heartbeat_interval_s = heartbeat_interval_s
        self._redelivery_delay_s = redelivery_delay_s
        self._redelivery_check_interval_s = redelivery_check_interval_s
        self._backpressure_threshold_pct = backpressure_threshold_pct
        self._max_redelivery_attempts = max_redelivery_attempts

        self.scope_database = None
        self._topics: Dict[str, TopicState] = defaultdict(
            lambda: TopicState(events=deque(maxlen=self._replay_size))
        )
        self._connections: Dict[str, ConnectionState] = {}
        self._subscription_to_connection: Dict[str, str] = {}
        self._topic_subscribers: Dict[str, Set[str]] = defaultdict(set)

        self._lock = asyncio.Lock()
        self._shutdown = False
        self._redelivery_task: Optional[asyncio.Task] = None

    # ===================
    # Connection lifecycle
    # ===================

    async def register_connection(
        self, connection_id: str, *, api_key: str | None = None
    ) -> asyncio.Queue:
        """Register new connection, returns event queue."""
        async with self._lock:
            conn = ConnectionState(connection_id=connection_id, api_key=api_key)
            self._connections[connection_id] = conn
            logger.info(f"Connection registered: {connection_id}")
            return conn.event_queue

    async def unregister_connection(self, connection_id: str) -> None:
        """Unregister connection and all its subscriptions."""
        async with self._lock:
            conn = self._connections.pop(connection_id, None)
            if conn:
                for sub_id in list(conn.subscriptions.keys()):
                    await self._unsubscribe_internal(sub_id)
                logger.info(f"Connection unregistered: {connection_id}")

    async def update_heartbeat(self, connection_id: str) -> None:
        """Update connection heartbeat timestamp."""
        async with self._lock:
            if connection_id in self._connections:
                self._connections[connection_id].last_heartbeat = time.monotonic()

    def _is_connection_healthy(self, conn: ConnectionState) -> bool:
        """Check if connection has recent heartbeat."""
        age = time.monotonic() - conn.last_heartbeat
        return age < (self._heartbeat_interval_s * 2)

    # ======================
    # Subscription management
    # ======================

    async def subscribe(
        self,
        connection_id: str,
        subscription_id: str,
        topics: Set[str],
        events: Optional[Set[str]] = None,
        filter_config: Optional[Dict[str, Any]] = None,
        last_sequence_num: Optional[int] = None,
        replay_count: Optional[int] = None,
    ) -> tuple:
        """
        Create subscription. Returns (replay_from, current_head).
        """
        topics = topics or {"*"}
        conn = self._connections.get(connection_id)
        if conn is None:
            raise ValueError(f"Unknown connection: {connection_id}")
        grant = await self._topic_grant(conn.api_key, topics)
        async with self._lock:
            if self._connections.get(connection_id) is not conn:
                raise ValueError(f"Unknown connection: {connection_id}")
            if subscription_id in self._subscription_to_connection:
                raise ValueError("Subscription ID is already in use")
            if not all(
                self._topic_allowed(conn.api_key, topic, grant) for topic in topics
            ):
                raise ValueError("Subscription scope is unavailable")
            sub = SubscriptionState(
                subscription_id=subscription_id,
                connection_id=connection_id,
                topics=topics,
                grant=grant,
                events=events or set(),
                filter_config=filter_config or {},
            )

            conn.subscriptions[subscription_id] = sub
            self._subscription_to_connection[subscription_id] = connection_id

            # Register for topic updates
            for topic in sub.topics:
                self._topic_subscribers[topic].add(subscription_id)

            # Handle replay if requested
            replay_from = 0
            current_head = 0

            if last_sequence_num is not None:
                for topic in sub.topics:
                    if topic != "*":
                        ts = self._topics.get(topic)
                        if ts:
                            head = self._replay_to_subscription(
                                sub, topic, last_sequence_num, replay_count or 100
                            )
                            current_head = max(current_head, head)
                        replay_from = last_sequence_num

            logger.info(
                f"Subscription created: {subscription_id} "
                f"topic_count={len(sub.topics)} event_count={len(sub.events)} "
                f"connection_id={connection_id} "
                f"topic_count={len(self._topic_subscribers)}"
            )
            return replay_from, current_head

    def _replay_to_subscription(
        self,
        sub: SubscriptionState,
        topic: str,
        from_seq: int,
        max_events: int,
    ) -> int:
        """Replay buffered events to subscription."""
        ts = self._topics.get(topic)
        if not ts:
            return 0

        conn = self._connections.get(sub.connection_id)
        if not conn:
            return 0

        head = 0
        count = 0
        for stored in ts.events:
            if not self._can_deliver(conn, sub, stored.event, sub.grant):
                continue
            head = stored.sequence_num
            if stored.sequence_num > from_seq and count < max_events:
                if not conn.event_queue.full():
                    conn.event_queue.put_nowait(
                        self._create_envelope(sub, topic, stored)
                    )
                    count += 1

        logger.debug(
            f"Replayed {count} events to {sub.subscription_id} for selected topic"
        )
        return head

    async def unsubscribe(
        self, subscription_id: str, *, connection_id: str | None = None
    ) -> None:
        """Remove subscription."""
        async with self._lock:
            if (
                connection_id is None
                or self._subscription_to_connection.get(subscription_id)
                == connection_id
            ):
                await self._unsubscribe_internal(subscription_id)

    async def _unsubscribe_internal(self, subscription_id: str) -> None:
        """Internal unsubscribe (assumes lock held)."""
        conn_id = self._subscription_to_connection.pop(subscription_id, None)
        if conn_id and conn_id in self._connections:
            conn = self._connections[conn_id]
            sub = conn.subscriptions.pop(subscription_id, None)
            if sub:
                for topic in sub.topics:
                    self._topic_subscribers[topic].discard(subscription_id)
                logger.info(f"Subscription removed: {subscription_id}")

    # ================
    # Event publishing
    # ================

    async def publish(
        self,
        source: str,
        topic: str,
        event: str,
        payload: Any,
        jobid: str = "",
        jobtag: str = "",
        status: str = "INFO",
    ) -> str:
        """Publish event, returns event UUID."""
        msg = EventMessage(
            id=str(uuid.uuid4()),
            source=source,
            api_key=topic,
            jobid=jobid,
            event=event,
            jobtag=jobtag,
            status=status,
            timestamp=current_milli_time(),
            payload=payload,
        )
        return await self.publish_event_message(msg)

    async def receive_delivery(self, notification: dict) -> None:
        """Forward a committed stream delivery to authorized connections on this gateway."""
        from marie.events.json_codec import loads

        delivery_id = uuid.UUID(notification['delivery_id'])
        row = await self.scope_database.fetchval(
            """SELECT jsonb_build_object('event',d.event,'input',d.input,
                       'org',d.organization_id,'tenant',d.tenant_id,'workspace',d.workspace_id,
                       'time',floor(extract(epoch from d.created_at)*1000)::bigint)::text
                 FROM marie_scheduler.event_delivery d
                WHERE d.id=$1 AND d.target->>'type'='messaging'
                  AND ((d.organization_id IS NULL AND d.tenant_id IS NULL
                        AND d.scope='PLATFORM' AND d.target->>'binding'='grpc_stream')
                       OR (d.scope='TENANT' AND EXISTS (SELECT FROM marie_runtime.event_target_registration t
                          WHERE t.organization_id=d.organization_id
                            AND (t.legacy_use_scope IS NULL OR (t.legacy_use_scope->>'tenant_id')::uuid=d.tenant_id)
                            AND (t.legacy_use_scope->>'workspace_id' IS NULL OR (t.legacy_use_scope->>'workspace_id')::uuid=d.workspace_id)
                            AND t.id::text=d.target->>'binding_id' AND t.alias=d.target->>'binding'
                            AND t.binding_digest=d.target->>'binding_digest' AND t.enabled
                            AND t.managed_by='operator' AND t.spec->>'type'='messaging'
                            AND t.spec->>'transport'='grpc_stream')))""",
            delivery_id,
        )
        if row is None:
            return
        record = loads(row)
        event = record['event']
        scope = 'PLATFORM' if record['org'] is None else 'TENANT'
        topic = (
            f"platform:{event.get('fabricgroupid', '')}"
            if scope == 'PLATFORM'
            else f"tenant:{record['tenant']}"
        )
        msg = EventMessage(
            id=event['id'],
            source=event['source'],
            api_key=topic,
            event=event['type'],
            jobid=event.get('subject', ''),
            jobtag=event['type'],
            status='INFO',
            timestamp=int(record['time']),
            payload=record['input'],
            scope=scope,
            organization_id=record['org'],
            tenant_id=record['tenant'],
            workspace_id=record['workspace'],
            fabric_group_id=event.get('fabricgroupid'),
        )
        await self.publish_event_message(msg)

    async def publish_event_message(self, msg: EventMessage) -> str:
        """Publish EventMessage to all matching subscriptions."""
        if self.scope_database is not None and msg.scope not in {"PLATFORM", "TENANT"}:
            raise ValueError("Live events require explicit ownership")
        async with self._lock:
            topic = msg.api_key
            ts = self._topics[topic]

            # Assign sequence number
            seq = ts.next_seq
            ts.next_seq += 1

            # Store in ring buffer
            stored = StoredEvent(sequence_num=seq, event=msg)
            ts.events.append(stored)

            # Debug: log subscription state before dispatch
            topic_subs = self._topic_subscribers.get(topic, set())
            wildcard_subs = self._topic_subscribers.get("*", set())
            logger.debug(
                f"Publishing event: seq={seq}, "
                f"topic_subs={len(topic_subs)}, wildcard_subs={len(wildcard_subs)}, "
                f"total_connections={len(self._connections)}"
            )

            # Dispatch to matching subscriptions
            self._dispatch_event(topic, seq, msg)

            return msg.id

    @staticmethod
    def _runtime_allowed(api_key: str | None, msg: EventMessage) -> bool:
        payload = msg.payload if isinstance(msg.payload, dict) else {}
        runtime = (
            msg.event == 'llm.dispatch.runtime.snapshot'
            or payload.get('event_type') == 'llm.dispatch.runtime.snapshot'
            or payload.get('component') == 'llm_dispatch_runtime'
        )
        return not runtime or APIKeyManager.can_observe_runtime(
            api_key, payload.get('fabric_group_id'), payload.get('tenant_id')
        )

    async def _topic_grant(
        self, token: str | None, topics: Set[str]
    ) -> EventGrant | None:
        if self.scope_database is not None and any(
            topic == '*' or topic.startswith('tenant:') for topic in topics
        ):
            return await resolve_event_grant(self.scope_database, token, 'events:read')
        return None

    def _topic_allowed(
        self, token: str | None, topic: str, grant: EventGrant | None
    ) -> bool:
        if topic.startswith("platform:"):
            return APIKeyManager.can_observe_runtime(
                token, topic.removeprefix("platform:")
            )
        if self.scope_database is None:
            return not topic.startswith("tenant:")
        if topic == "*":
            policy = APIKeyManager.get_keys().get(token, {})
            if any(
                APIKeyManager.can_observe_runtime(token, f)
                for f in policy.get("allowed_fabrics", ())
            ):
                return True
        elif not topic.startswith("tenant:"):
            return False
        return bool(grant and (topic == "*" or topic == f"tenant:{grant.tenant_id}"))

    def _scope_allowed(
        self, token: str | None, msg: EventMessage, grant: EventGrant | None
    ) -> bool:
        if msg.scope == 'PLATFORM':
            return APIKeyManager.can_observe_runtime(token, msg.fabric_group_id)
        if msg.scope == 'TENANT':
            return bool(
                grant
                and str(grant.organization_id) == msg.organization_id
                and str(grant.tenant_id) == msg.tenant_id
                and (
                    grant.workspace_id is None
                    or str(grant.workspace_id) == msg.workspace_id
                )
            )
        return msg.scope is None and self._runtime_allowed(token, msg)

    def _can_deliver(
        self,
        conn: ConnectionState,
        sub: SubscriptionState,
        msg: EventMessage,
        grant: EventGrant | None,
    ) -> bool:
        return (
            (not sub.events or msg.event in sub.events)
            and self._matches_filter(msg, sub.filter_config)
            and self._scope_allowed(conn.api_key, msg, grant)
        )

    async def authorize_stream_write(
        self, connection_id: str, envelope: EventEnvelope
    ) -> bool:
        conn = self._connections.get(connection_id)
        sub = conn.subscriptions.get(envelope.subscription_id) if conn else None
        if sub is None or envelope.ack_id not in sub.pending_ack:
            return False
        grant = (
            await self._topic_grant(conn.api_key, {envelope.topic})
            if envelope.event.scope == 'TENANT'
            else None
        )
        if (
            self._connections.get(connection_id) is not conn
            or conn.subscriptions.get(envelope.subscription_id) is not sub
            or envelope.ack_id not in sub.pending_ack
        ):
            return False
        if not self._can_deliver(conn, sub, envelope.event, grant):
            sub.pending_ack.pop(envelope.ack_id, None)
            return False
        return True

    def _dispatch_event(self, topic: str, seq: int, msg: EventMessage) -> None:
        """Dispatch event to all matching subscriptions."""
        # Get subscribers for this topic and wildcard
        sub_ids = self._topic_subscribers.get(
            topic, set()
        ) | self._topic_subscribers.get("*", set())

        dispatched_count = 0
        for sub_id in sub_ids:
            conn_id = self._subscription_to_connection.get(sub_id)
            if not conn_id:
                logger.debug(f"No connection for subscription {sub_id}")
                continue

            conn = self._connections.get(conn_id)
            if not conn:
                logger.debug(
                    f"Connection {conn_id} not found for subscription {sub_id}"
                )
                continue

            sub = conn.subscriptions.get(sub_id)
            if not sub:
                logger.debug(f"Subscription {sub_id} not in connection {conn_id}")
                continue

            if not self._can_deliver(conn, sub, msg, sub.grant):
                continue

            # Check backpressure
            self._check_backpressure(conn, sub, msg)

            # Create and queue envelope
            envelope = self._create_envelope(sub, topic, StoredEvent(seq, msg))
            if conn.event_queue.full():
                sub.pending_ack[envelope.ack_id].delivery_attempt = 0
                logger.debug(f"Queue full for subscription {sub_id}, delivery pending")
                continue
            conn.event_queue.put_nowait(envelope)
            dispatched_count += 1

        if dispatched_count == 0 and len(sub_ids) > 0:
            logger.debug(
                f"Event not dispatched to any of {len(sub_ids)} potential subscribers"
            )
        elif dispatched_count > 0:
            logger.debug(f"Event dispatched to {dispatched_count} subscriber(s)")

    def _matches_filter(self, msg: EventMessage, filter_config: Dict[str, Any]) -> bool:
        """Check if event matches subscription filter."""
        if not filter_config:
            return True

        # Source filters
        include_sources = filter_config.get("include_sources", [])
        if include_sources and msg.source not in include_sources:
            return False

        exclude_sources = filter_config.get("exclude_sources", [])
        if msg.source in exclude_sources:
            return False

        # Job ID filter
        jobids = filter_config.get("jobids", [])
        if jobids and msg.jobid not in jobids:
            return False

        return True

    def _check_backpressure(
        self, conn: ConnectionState, sub: SubscriptionState, event: EventMessage
    ) -> None:
        if (
            self._max_in_flight <= 0
            or sub.pressure_event is not None
            or conn.event_queue.full()
        ):
            return
        if (
            len(sub.pending_ack) * 100
            >= self._max_in_flight * self._backpressure_threshold_pct
        ):
            sub.pressure_event = event
            conn.event_queue.put_nowait(("backpressure", sub))

    async def stream_backpressure(
        self, connection_id: str, sub: SubscriptionState
    ) -> BackpressureSignal | None:
        conn = self._connections.get(connection_id)
        event = sub.pressure_event
        if (
            not conn
            or conn.subscriptions.get(sub.subscription_id) is not sub
            or event is None
        ):
            return None
        sub.pressure_event = None
        grant = await self._topic_grant(conn.api_key, sub.topics)
        if (
            self._connections.get(connection_id) is not conn
            or conn.subscriptions.get(sub.subscription_id) is not sub
            or not self._can_deliver(conn, sub, event, grant)
        ):
            return None
        count = sum(
            self._can_deliver(conn, sub, item.event, grant)
            for item in sub.pending_ack.values()
        )
        percent = count * 100 / self._max_in_flight
        if percent < self._backpressure_threshold_pct:
            return None
        return BackpressureSignal(sub.subscription_id, int(percent * 10), count)

    async def stream_replay_head(
        self, connection_id: str, subscription_id: str, head: int
    ) -> int:
        """Recheck a queued replay confirmation before exposing its watermark."""
        conn = self._connections.get(connection_id)
        sub = conn.subscriptions.get(subscription_id) if conn else None
        if sub is None or not head:
            return 0
        grant = await self._topic_grant(conn.api_key, sub.topics)
        if (
            self._connections.get(connection_id) is not conn
            or conn.subscriptions.get(subscription_id) is not sub
        ):
            return 0
        return max(
            (
                stored.sequence_num
                for topic in sub.topics
                if topic in self._topics
                for stored in self._topics[topic].events
                if stored.sequence_num <= head
                and self._can_deliver(conn, sub, stored.event, grant)
            ),
            default=0,
        )

    def _create_envelope(
        self,
        sub: SubscriptionState,
        topic: str,
        stored: StoredEvent,
    ) -> EventEnvelope:
        """Create event envelope with ack tracking."""
        ack_id = str(uuid.uuid4())

        in_flight = InFlightEvent(
            ack_id=ack_id,
            subscription_id=sub.subscription_id,
            topic=topic,
            sequence_num=stored.sequence_num,
            event=stored.event,
            sent_at=time.monotonic(),
        )
        sub.pending_ack[ack_id] = in_flight

        return EventEnvelope(
            ack_id=ack_id,
            subscription_id=sub.subscription_id,
            topic=topic,
            sequence_num=stored.sequence_num,
            event=stored.event,
            delivery_attempt=1,
        )

    # ================
    # Acknowledgments
    # ================

    async def acknowledge_individual(
        self, subscription_id: str, ack_ids: list, *, connection_id: str | None = None
    ) -> None:
        """Acknowledge specific events by ack_id."""
        async with self._lock:
            conn_id = self._subscription_to_connection.get(subscription_id)
            if connection_id is not None and conn_id != connection_id:
                return
            if not conn_id:
                return

            conn = self._connections.get(conn_id)
            if not conn:
                return

            sub = conn.subscriptions.get(subscription_id)
            if not sub:
                return

            for ack_id in ack_ids:
                if ack_id in sub.pending_ack:
                    sub.pending_ack.pop(ack_id)

    async def acknowledge_cumulative(
        self,
        subscription_id: str,
        topic: str,
        up_to_seq: int,
        *,
        connection_id: str | None = None,
    ) -> None:
        """Acknowledge all events up to sequence number for topic."""
        async with self._lock:
            conn_id = self._subscription_to_connection.get(subscription_id)
            if connection_id is not None and conn_id != connection_id:
                return
            if not conn_id:
                return

            conn = self._connections.get(conn_id)
            if not conn:
                return

            sub = conn.subscriptions.get(subscription_id)
            if not sub:
                return

            # Update watermark
            sub.last_acked_seq[topic] = max(sub.last_acked_seq.get(topic, 0), up_to_seq)

            # Remove acked in-flight events
            to_remove = [
                ack_id
                for ack_id, inf in sub.pending_ack.items()
                if inf.topic == topic and inf.sequence_num <= up_to_seq
            ]
            for ack_id in to_remove:
                sub.pending_ack.pop(ack_id)

    # ======
    # Replay
    # ======

    async def get_replay_buffer(
        self,
        topic: str,
        from_seq: int,
        max_events: int,
        *,
        api_key: str | None = None,
    ) -> tuple:
        """Get events from replay buffer. Returns (events, head, has_more)."""
        async with self._lock:
            ts = self._topics.get(topic)
            snapshot = tuple(ts.events) if ts else ()

        grant = await self._topic_grant(api_key, {topic})
        if not self._topic_allowed(api_key, topic, grant):
            return [], 0, False
        visible = [
            stored
            for stored in snapshot
            if self._scope_allowed(api_key, stored.event, grant)
        ]
        head = visible[-1].sequence_num if visible else 0
        events = [stored for stored in visible if stored.sequence_num > from_seq]
        limit = max(max_events, 0)
        return events[:limit], head, len(events) > limit

    async def start(self) -> None:
        """Start background workers."""
        self._shutdown = False
        self._redelivery_task = asyncio.create_task(self._redelivery_worker())
        logger.info("GrpcEventBroker started")

    async def stop(self) -> None:
        """Stop background workers."""
        self._shutdown = True
        if self._redelivery_task:
            self._redelivery_task.cancel()
            try:
                await self._redelivery_task
            except asyncio.CancelledError:
                pass
        logger.info("GrpcEventBroker stopped")

    async def _redelivery_worker(self) -> None:
        """Background worker to redeliver unacked events."""
        while not self._shutdown:
            await asyncio.sleep(self._redelivery_check_interval_s)

            async with self._lock:
                now = time.monotonic()

                for conn in self._connections.values():
                    # Skip unhealthy connections
                    if not self._is_connection_healthy(conn):
                        continue

                    for sub in conn.subscriptions.values():
                        for ack_id, in_flight in list(sub.pending_ack.items()):
                            age = now - in_flight.sent_at

                            if age > self._ack_timeout_s:
                                if not self._can_deliver(
                                    conn, sub, in_flight.event, sub.grant
                                ):
                                    sub.pending_ack.pop(ack_id)
                                    continue
                                if (
                                    in_flight.delivery_attempt
                                    < self._max_redelivery_attempts
                                ):
                                    envelope = EventEnvelope(
                                        ack_id=ack_id,
                                        subscription_id=sub.subscription_id,
                                        topic=in_flight.topic,
                                        sequence_num=in_flight.sequence_num,
                                        event=in_flight.event,
                                        delivery_attempt=in_flight.delivery_attempt + 1,
                                    )

                                    try:
                                        conn.event_queue.put_nowait(envelope)
                                        in_flight.delivery_attempt += 1
                                        in_flight.sent_at = now
                                        logger.debug(
                                            f"Redelivering event {ack_id} "
                                            f"attempt {in_flight.delivery_attempt}"
                                        )
                                    except asyncio.QueueFull:
                                        pass
                                else:
                                    # Max attempts exceeded, drop
                                    sub.pending_ack.pop(ack_id)
                                    logger.warning(
                                        f"Event {ack_id} dropped after "
                                        f"{self._max_redelivery_attempts} attempts"
                                    )

    def stats(self) -> Dict[str, Any]:
        """Get broker statistics."""
        total_in_flight = 0
        for conn in self._connections.values():
            for sub in conn.subscriptions.values():
                total_in_flight += len(sub.pending_ack)

        return {
            "connections": len(self._connections),
            "subscriptions": len(self._subscription_to_connection),
            "topics": len(self._topics),
            "in_flight_events": total_in_flight,
            "topic_stats": {
                topic: {"head": ts.next_seq - 1, "buffered": len(ts.events)}
                for topic, ts in self._topics.items()
            },
        }
