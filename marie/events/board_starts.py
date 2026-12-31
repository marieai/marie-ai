"""Record public trigger receipts. Studio alone admits cases and launches sessions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from psycopg.types.json import Jsonb

from marie.events.json_codec import dumps
from marie.events.targets import TargetRejected, lock_delivery_target

if TYPE_CHECKING:
    from marie.sensors.types import RunRequest
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


async def admit_event(
    pool: AsyncPostgresConnectionPool,
    delivery_id: str,
    org: str,
    binding: dict[str, Any],
    event: dict[str, Any],
) -> dict[str, bool]:
    """Accept only live deliveries to the exact managed rule and release."""
    depth = event.get('mariedepth', 0)
    if (
        type(depth) is not int
        or not 0 <= depth < 16
        or not isinstance(event.get('data'), dict)
    ):
        raise TargetRejected('Invalid board event')
    data = event['data']
    properties = binding.get('input_schema', {}).get('properties')
    if properties is not None:
        data = {key: data[key] for key in properties if key in data}
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "SELECT pg_advisory_xact_lock_shared(hashtextextended('event-rule:'||$1::uuid::text,0))",
            org,
        )
        await lock_delivery_target(conn, delivery_id, org)
        # Do not expose the private case ID in an organization delivery receipt.
        receipt = await conn.fetchval(
            """WITH eligible AS (
            SELECT r.definition_id,r.version,e.event_id::text AS occurrence
              FROM marie_scheduler.event_delivery e
              JOIN marie_studio.agent_board_releases r ON r.rule_id=e.rule_id
              JOIN marie_studio.agent_board_definitions b ON b.id=r.definition_id AND b.organization_id=e.organization_id
             WHERE e.id=$1 AND e.organization_id=$2 AND e.run_scope='live' AND e.status='in_flight'
               AND b.active AND b.published_version=r.version AND r.id=$3
               AND r.snapshot#>>'{draft,groupId}'=$4 AND r.snapshot#>>'{draft,event,source}'=$5
               AND r.snapshot#>>'{draft,event,type}'=$6
               AND EXISTS (SELECT 1 FROM marie_runtime.event_source_registration s
                 WHERE s.organization_id=e.organization_id AND s.source=$5 AND s.enabled)
            ), submitted AS (
              INSERT INTO marie_studio.agent_board_requests(definition_id,version,origin,occurrence,input)
              SELECT definition_id,version,'event',occurrence,$7 FROM eligible
              ON CONFLICT(definition_id,origin,occurrence) DO NOTHING
            ) SELECT 1 FROM eligible""",
            delivery_id,
            org,
            binding['release_id'],
            binding['fabric_group_id'],
            event['source'],
            event['type'],
            Jsonb(data, dumps=dumps),
        )
        if not receipt:
            raise TargetRejected('Board trigger unavailable')
    return {'accepted': True}


async def admit_schedule(
    pool: AsyncPostgresConnectionPool,
    sensor_id: str,
    fabric: str | None,
    request: RunRequest,
) -> str | None:
    """Bind the native sensor occurrence to the published inputs, including on tick recovery."""
    config = request.run_config or {}
    if config.get('fabric_group_id') != fabric or str(sensor_id) != config.get(
        'release_id'
    ):
        return None
    if not request.run_key or not config.get('scheduled_at') or not fabric:
        return None
    async with pool.acquire() as conn, conn.transaction():
        receipt = await conn.fetchval(
            """INSERT INTO marie_studio.agent_board_requests(definition_id,version,origin,occurrence,input)
            SELECT r.definition_id,r.version,'schedule',$1,
                   COALESCE(r.snapshot#>'{draft,schedule,input}',jsonb_build_object('scheduled_at',$1::text))
              FROM marie_scheduler.sensor s
              JOIN marie_studio.agent_board_releases r ON r.id=s.external_id AND r.id=s.id
              JOIN marie_studio.agent_board_definitions b ON b.id=r.definition_id
             WHERE s.id=$2 AND s.sensor_type='schedule' AND s.status='active'
               AND s.target_job_name='blackboard_start' AND b.active AND b.published_version=r.version
               AND r.id=$3 AND s.config->>'fabric_group_id'=$4 AND r.snapshot#>>'{draft,groupId}'=$4
               AND s.config->>'cron'=$5 AND r.snapshot#>>'{draft,schedule,cron}'=$5
               AND s.config->>'timezone'='UTC'
            ON CONFLICT(definition_id,origin,occurrence) DO NOTHING RETURNING case_id""",
            config['scheduled_at'],
            sensor_id,
            config.get('release_id'),
            fabric,
            config.get('cron'),
        )
        if receipt:
            await conn.execute(
                """INSERT INTO marie_scheduler.sensor_run_key(sensor_id,run_key,job_id)
                   VALUES ($1,$2,$3) ON CONFLICT DO NOTHING""",
                sensor_id,
                request.run_key,
                receipt,
            )
        else:
            receipt = await conn.fetchval(
                """SELECT job_id FROM marie_scheduler.sensor_run_key WHERE sensor_id=$1 AND run_key=$2""",
                sensor_id,
                request.run_key,
            )
        return str(receipt) if receipt else None
