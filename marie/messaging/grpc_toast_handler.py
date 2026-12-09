"""Hand off a leased stream delivery to listening gateways after commit."""

from marie.events.json_codec import dumps
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


async def notify_stream_delivery(
    pool: AsyncPostgresConnectionPool, delivery_id: str
) -> None:
    await pool.execute(
        "SELECT pg_notify('event_stream_delivery',$1)",
        dumps({'delivery_id': delivery_id}),
    )
