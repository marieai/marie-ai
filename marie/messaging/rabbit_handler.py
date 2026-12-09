from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any

from pika.exchange_type import ExchangeType

from marie.messaging.events import EventMessage
from marie.messaging.rabbitmq import BlockingPikaClient
from marie.messaging.toast_handler import ToastHandler


class RabbitMQToastHandler(ToastHandler):
    """Publish a mandatory message with a broker confirmation per delivery."""

    def __init__(self, config: dict, **kwargs: Any) -> None:
        self.config = config

    async def deliver_once(self, notification: EventMessage) -> None:
        if not self.config.get('enabled'):
            raise RuntimeError('RabbitMQ messaging transport is disabled')
        await asyncio.to_thread(self._publish, notification)

    def _publish(self, notification: EventMessage) -> None:
        exchange = f'{notification.api_key}.events'
        queue = f'{notification.api_key}.all-events'
        # A blocking pika channel must stay on the thread that created it.
        client = BlockingPikaClient(self.config, single_attempt=True)
        try:
            client.exchange_declare(exchange, ExchangeType.topic, durable=True)
            client.declare_queue(queue, durable=True)
            client.queue_bind(queue, exchange, '#')
            client.publish_message(
                exchange,
                notification.event,
                asdict(notification),
                max_retries=1,
                persistent=True,
            )
        finally:
            client.close()
