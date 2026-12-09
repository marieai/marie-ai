from __future__ import annotations

import asyncio
from decimal import Decimal

from marie.messaging.events import EventMessage
from marie.messaging.grpc_event_broker import EventEnvelope, GrpcEventBroker
from marie.messaging.grpc_event_service import EventStreamServicer


def event() -> EventMessage:
    return EventMessage(
        id='event',
        source='urn:test:stream',
        api_key='topic',
        jobid='job',
        event='test.changed',
        jobtag='test',
        status='ok',
        timestamp=1,
        payload={'amount': Decimal('12.75'), 'nested': [Decimal('1.5')]},
    )


def test_decimal_cloud_event_fields_remain_numbers_on_grpc() -> None:
    message = EventStreamServicer(GrpcEventBroker())._build_event_message(
        EventEnvelope(
            ack_id='ack',
            subscription_id='sub',
            topic='topic',
            sequence_num=1,
            event=event(),
            delivery_attempt=1,
        )
    )
    payload = message.event.event.payload
    assert payload.fields['amount'].WhichOneof('kind') == 'number_value'
    assert payload['amount'] == 12.75 and payload['nested'][0] == 1.5


async def test_full_transport_queue_retains_delivery_without_consuming_retry_budget() -> (
    None
):
    broker = GrpcEventBroker(
        max_in_flight=0,
        ack_timeout_s=0,
        redelivery_check_interval_s=0.005,
        max_redelivery_attempts=2,
    )
    await broker.register_connection('conn')
    conn = broker._connections['conn']
    conn.event_queue = asyncio.Queue(maxsize=1)
    await broker.subscribe('conn', 'sub', {'topic'})
    conn.event_queue.put_nowait('busy')
    await broker.publish_event_message(event())
    sub = conn.subscriptions['sub']
    assert len(sub.pending_ack) == 1
    await broker.start()
    try:
        # More than the maximum retry count elapses while transport remains full.
        await asyncio.sleep(0.04)
        assert len(sub.pending_ack) == 1
        assert next(iter(sub.pending_ack.values())).delivery_attempt == 0
        assert conn.event_queue.get_nowait() == 'busy'
        envelope = await asyncio.wait_for(conn.event_queue.get(), 1)
        assert envelope.event.id == 'event' and envelope.delivery_attempt == 1
        assert await broker.authorize_stream_write('conn', envelope)
        await broker.acknowledge_individual(
            'sub', [envelope.ack_id], connection_id='conn'
        )
        assert not sub.pending_ack
    finally:
        await broker.stop()
