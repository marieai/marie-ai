"""Durable CloudEvent routing, target admission and scoped recovery operations."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import time
from collections.abc import Collection, Mapping
from datetime import datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from opentelemetry import metrics
from psycopg.types.json import Jsonb

from marie.events.blackboard import recipients
from marie.events.json_codec import dumps, loads
from marie.events.pattern import (
    Pattern,
    compile_pattern,
    transform_input,
    validate_mapping,
)
from marie.events.target_registry import platform_messaging_target
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)

if TYPE_CHECKING:
    from marie.events.targets import SchedulerTargetDispatcher

RecordId = str | UUID

_LOG = logging.getLogger(__name__)
_METER = metrics.get_meter('marie.events')
_MATCHES = _METER.create_counter('event_bus_rule_matches')
_ATTEMPTS = _METER.create_counter('event_bus_delivery_attempts')
_TARGET_SECONDS = _METER.create_histogram('event_bus_target_seconds', unit='s')
_DB = 'marie_scheduler'
_BATCH = 100
_BOARD_BATCH = 8
# Keep the indexed event position inside the live/archive union during point lookups.
DELIVERY_LOOKUP = f"""LATERAL (
    SELECT h.* FROM {_DB}.event_delivery_readable h
    WHERE h.id=d.id AND h.event_log_id=d.event_log_id OFFSET 0
) hydrated"""
_RULE = f"""
    SELECT r.id,r.organization_id,
           r.name,r.deleted,r.revision,r.created_at,r.updated_at,
           v.enabled,v.pattern,v.targets,v.after_position,
           lower({_DB}.event_owner_scope(r.organization_id)) AS scope,'default' AS bus
    FROM {_DB}.event_rule r JOIN {_DB}.event_rule_revision v
    ON v.rule_id=r.id AND v.revision=r.revision"""
_ACTIVE_OWNER = (
    'EXISTS (SELECT FROM marie_runtime.organization o WHERE o.id=r.organization_id)'
)


class PermanentDeliveryError(ValueError):
    retryable = False


def _first(row: Any) -> Any:
    return next(iter(row.values())) if isinstance(row, Mapping) else row[0]


async def _rows(
    conn: AsyncPostgresConnection | AsyncPostgresConnectionPool, query: str, *args
) -> list[dict]:
    return [
        loads(_first(row))
        for row in await conn.fetch(f'SELECT to_jsonb(q)::text FROM ({query}) q', *args)
    ]


async def _one(
    conn: AsyncPostgresConnection | AsyncPostgresConnectionPool, query: str, *args
) -> dict:
    rows = await _rows(conn, query, *args)
    if not rows:
        raise LookupError('Record not found')
    return rows[0]


@lru_cache(maxsize=4096)
def _matcher(pattern: str) -> Pattern:
    return compile_pattern(loads(pattern))


def _matches(pattern: dict, event: dict) -> bool:
    return _matcher(dumps(pattern, sort_keys=True))(event)


def _uuid(value: Any) -> str:
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid UUID') from exc


def _limit(limit: int) -> int:
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError('limit must be between 1 and 500')
    return limit


async def _org_gate(conn: AsyncPostgresConnection, org: RecordId) -> None:
    await conn.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended('event-rule:'||$1::uuid::text,0))",
        org,
    )


def _replay_range(low: Any, high: Any) -> tuple[str, Any, Any]:
    if type(low) is int and type(high) is int and 0 <= low <= high < 2**63:
        predicate = 'e.event_log_id BETWEEN $3::bigint AND $4::bigint'
    elif isinstance(low, str) and isinstance(high, str):
        try:
            low = datetime.fromisoformat(low)
            high = datetime.fromisoformat(high)
            if low.tzinfo is None or high.tzinfo is None or low > high:
                raise ValueError()
        except ValueError as error:
            raise ValueError(
                'Replay timestamps must be ordered and include offsets'
            ) from error
        predicate = 'e.received_at BETWEEN $3::timestamptz AND $4::timestamptz'
    else:
        raise ValueError('Replay requires an inclusive position or timestamp range')
    return predicate, low, high


def _rule_definition(
    body: dict, scope: str
) -> tuple[str, bool, dict, list[tuple[dict, dict]]]:
    if not isinstance(body, dict) or set(body) - {
        'name',
        'enabled',
        'scope',
        'bus',
        'pattern',
        'targets',
    }:
        raise ValueError('Unsupported rule property')
    if (
        body.get('scope', scope) not in (scope, scope.lower())
        or body.get('bus', 'default') != 'default'
    ):
        raise ValueError(f'Expected a {scope.lower()} rule on the default bus')
    name = body.get('name')
    if not isinstance(name, str) or not name.strip() or len(name) > 256:
        raise ValueError('A rule name of 1 to 256 characters is required')
    enabled = body.get('enabled', True)
    if type(enabled) is not bool:
        raise ValueError('enabled must be boolean')
    pattern = body.get('pattern')
    compile_pattern(pattern)
    targets = body.get('targets')
    minimum = 0 if scope == 'PLATFORM' and not enabled else 1
    if not isinstance(targets, list) or not minimum <= len(targets) <= 5:
        raise ValueError(f'A rule requires {minimum} to 5 targets')
    inputs = []
    ids = set()
    for target in targets:
        if not isinstance(target, dict):
            raise ValueError('Expected a target object')
        identifier = target.get('id')
        if (
            not isinstance(identifier, str)
            or not identifier
            or len(identifier) > 128
            or identifier in ids
        ):
            raise ValueError(
                'Each target needs a distinct id of at most 128 characters'
            )
        ids.add(identifier)
        validate_mapping(target)
        policy = {k: target[k] for k in ('ordered', 'on_dead', 'retry') if k in target}
        if type(policy.get('ordered', True)) is not bool or policy.get(
            'on_dead', 'block'
        ) not in ('block', 'skip'):
            raise ValueError('Invalid target ordering or failure disposition')
        retry = policy.get('retry', {})
        if not isinstance(retry, dict) or set(retry) - {
            'max_retries',
            'max_age_seconds',
        }:
            raise ValueError('Unknown retry policy')
        for field, low, high, default in (
            ('max_retries', 0, 100, 9),
            ('max_age_seconds', 1, 86400, 86400),
        ):
            value = retry.get(field, default)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{field} must be an integer between {low} and {high}')
        inputs.append(({k: v for k, v in target.items() if k not in policy}, policy))
    return name, enabled, pattern, inputs


async def _revision(
    conn: AsyncPostgresConnection,
    rule_id: RecordId,
    revision: int,
    org: RecordId | None,
    enabled: bool,
    pattern: dict,
    targets: list[dict],
) -> None:
    await conn.execute(
        f'''INSERT INTO {_DB}.event_rule_revision(rule_id,revision,after_position,enabled,pattern,targets)
        SELECT $1,$2,COALESCE(MAX(event_log_id),0),$4,$5,$6 FROM {_DB}.event_bus_receipt
        WHERE organization_id=$3 OR ($3::uuid IS NULL AND organization_id IS NULL)''',
        rule_id,
        revision,
        org,
        enabled,
        Jsonb(pattern, dumps=dumps),
        Jsonb(targets, dumps=dumps),
    )


async def _apply_disposition(
    conn: AsyncPostgresConnection,
    row: dict,
    action: str,
    operator: str | None,
    request_id: str | None,
) -> dict:
    delivery_id = row['id']
    if operator is None:
        operator = 'internal'
    if request_id is None:
        request_id = str(uuid4())
    if (
        not isinstance(operator, str)
        or not 1 <= len(operator) <= 256
        or not isinstance(request_id, str)
        or not 1 <= len(request_id) <= 128
    ):
        raise ValueError(
            'Expected an operator identity and a stable disposition request_id'
        )
    old = await _rows(
        conn,
        f'''SELECT * FROM {_DB}.event_delivery_disposition
        WHERE delivery_id=$1 AND request_id=$2''',
        delivery_id,
        request_id,
    )
    response = {'id': delivery_id, 'status': action, 'request_id': request_id}
    if old:
        if old[0]['action'] != action or old[0]['actor'] != operator:
            raise ValueError('Conflicting disposition request_id')
        return response
    if action == 'pending' and row['last_error'] == 'invalid_input_mapping':
        raise ValueError(
            'Replay with a corrected rule to change an invalid pinned mapping'
        )
    if row['status'] != 'dead':
        raise ValueError('Only a dead delivery accepts an operator disposition')
    await conn.execute(
        f'''INSERT INTO {_DB}.event_delivery_disposition
        (delivery_id,request_id,actor,action,previous_attempts,previous_error,previous_exhausted_limit)
        VALUES ($1,$2,$3,$4,$5,$6,$7)''',
        delivery_id,
        request_id,
        operator,
        action,
        row['attempts'],
        row['last_error'],
        row['exhausted_limit'],
    )
    await conn.execute(
        f'''UPDATE {_DB}.event_delivery SET status=$2, attempts=0,retry_started_at=now(),exhausted_limit=NULL,
        next_attempt_at=now(),completed_at=CASE WHEN $2='skipped' THEN now() ELSE NULL END WHERE id=$1''',
        delivery_id,
        action,
    )
    await conn.execute("SELECT pg_notify('event_delivery','{}')")
    return response


_DELIVERY_FOR_UPDATE = f'SELECT d.id,d.status,d.last_error,d.attempts,d.exhausted_limit FROM {_DB}.event_delivery d'
_PLATFORM_DELIVERY = f"""d.organization_id IS NULL AND EXISTS (
    SELECT FROM {_DB}.event_bus_readable e WHERE e.event_log_id=d.event_log_id AND e.payload->>'fabricgroupid'=$1) AND
    d.rule_id=(SELECT id FROM {_DB}.event_rule WHERE organization_id IS NULL AND name=$2)"""


class PlatformSubscriptions:
    """Manage the fabric's default subscription under the platform publisher lock."""

    def __init__(self, pool: AsyncPostgresConnectionPool, fabric: str) -> None:
        self.pool = pool
        if (
            not isinstance(fabric, str)
            or not fabric.strip()
            or fabric != fabric.strip()
        ):
            raise ValueError('Expected a fabric ID')
        self.fabric = fabric
        self.name = f'gateway.{fabric}.platform-notifications'
        if len(self.name) > 256:
            raise ValueError('Fabric ID exceeds the maximum subscription name length')
        self.query = _RULE + ' WHERE r.organization_id IS NULL AND r.name=$1'

    async def get(self) -> dict:
        return await _one(self.pool, self.query, self.name)

    async def deliveries(
        self, *, dead_only: bool = False, limit: int = 100
    ) -> list[dict]:
        return await _rows(
            self.pool,
            f"""SELECT d.id,d.event_id,d.event_log_id,d.target_id,d.status,d.attempts,d.total_attempts,
                d.last_error,d.exhausted_limit,d.created_at FROM {_DB}.event_delivery d
                WHERE {_PLATFORM_DELIVERY} AND (NOT $3 OR d.status='dead')
                ORDER BY d.created_at DESC,d.id LIMIT $4""",
            self.fabric,
            self.name,
            dead_only,
            _limit(limit),
        )

    async def dispose_delivery(
        self, delivery_id: RecordId, action: str, request_id: str
    ) -> dict:
        if action not in ('redrive', 'skip') or not request_id:
            raise ValueError(
                'Expected a redrive or skip action and a stable request ID'
            )
        async with self.pool.acquire() as conn, conn.transaction():
            row = await _one(
                conn,
                f'{_DELIVERY_FOR_UPDATE} WHERE {_PLATFORM_DELIVERY} AND d.id=$3 FOR UPDATE',
                self.fabric,
                self.name,
                _uuid(delivery_id),
            )
            actor = await conn.fetchval('SELECT session_user::text')
            return await _apply_disposition(
                conn,
                row,
                'pending' if action == 'redrive' else 'skipped',
                actor,
                request_id,
            )

    async def seed(self, available: Collection[str]) -> dict:
        targets = [
            {'id': binding, 'type': 'messaging', 'binding': binding}
            for binding in sorted(available)
        ]
        return await self._save(
            {'pattern': {}, 'targets': targets, 'enabled': bool(targets)},
            expected_revision=None,
        )

    async def put(self, spec: dict, *, expected_revision: int) -> dict:
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError('Expected a nonnegative subscription revision')
        return await self._save(spec, expected_revision=expected_revision)

    async def _save(self, spec: dict, *, expected_revision: int | None) -> dict:
        if not isinstance(spec, dict) or set(spec) - {'enabled', 'pattern', 'targets'}:
            raise ValueError(
                'Expected a platform subscription with enabled, pattern and targets'
            )
        _, enabled, pattern, inputs = _rule_definition(
            {**spec, 'name': self.name}, 'PLATFORM'
        )
        if pattern.get('fabricgroupid', [self.fabric]) != [self.fabric]:
            raise ValueError('Subscription pattern must select only its own fabric')
        pattern = {**pattern, 'fabricgroupid': [self.fabric]}
        targets = [
            {**platform_messaging_target(target, self.fabric), **policy}
            for target, policy in inputs
        ]

        async with self.pool.acquire() as conn, conn.transaction():
            # Publication takes the same lock before assigning the next log position.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('event-rule:platform',0))"
            )
            rows = await _rows(conn, self.query, self.name)
            rule = rows[0] if rows else None
            revision = rule['revision'] if rule else 0
            if expected_revision is not None and revision != expected_revision:
                raise ValueError(
                    f'Subscription revision changed (current revision {revision})'
                )
            if rule:
                if expected_revision is None:
                    # An older gateway could seed a redundant PostgreSQL tracking copy.
                    targets = [t for t in rule['targets'] if t.get('binding') != 'psql']
                    if len(targets) == len(rule['targets']):
                        return rule
                    enabled = rule['enabled'] and bool(targets)
                    pattern = rule['pattern']
                elif await conn.fetchval(
                    f"""SELECT enabled=$3 AND pattern=$4::jsonb AND targets=$5::jsonb
                        FROM {_DB}.event_rule_revision WHERE rule_id=$1 AND revision=$2""",
                    rule['id'],
                    revision,
                    enabled,
                    Jsonb(pattern, dumps=dumps),
                    Jsonb(targets, dumps=dumps),
                ):
                    return rule
                rule_id = rule['id']
                await conn.execute(
                    f'UPDATE {_DB}.event_rule SET revision=revision+1,updated_at=clock_timestamp() WHERE id=$1',
                    rule_id,
                )
            else:
                rule_id = await conn.fetchval(
                    f'INSERT INTO {_DB}.event_rule(name) VALUES ($1) RETURNING id',
                    self.name,
                )
            await _revision(
                conn, rule_id, revision + 1, None, enabled, pattern, targets
            )
            return await _one(conn, self.query, self.name)


class EventRouter:
    """Consume committed publish markers and dispatch durable target occurrences."""

    def __init__(
        self,
        pool: AsyncPostgresConnectionPool,
        dispatch: SchedulerTargetDispatcher,
        *,
        poll_seconds: float = 1,
        concurrency: int = 10,
    ) -> None:
        if concurrency < 1 or poll_seconds <= 0:
            raise ValueError(
                'Positive worker concurrency and polling interval required'
            )
        self.pool = pool
        self.dispatch = dispatch
        self.poll_seconds = poll_seconds
        self.concurrency = concurrency
        self._wake = asyncio.Event()
        self._stopped = False
        self.last_success_at: float | None = None

    async def wake(self, payload: Any = None) -> None:
        self._wake.set()

    def stop(self) -> None:
        self._stopped = True
        self._wake.set()

    async def list_rules(self, organization_id: RecordId) -> list[dict]:
        return await _rows(
            self.pool,
            _RULE
            + f' WHERE r.organization_id=$1 AND NOT r.deleted ORDER BY r.created_at,r.id',
            organization_id,
        )

    async def get_rule(self, organization_id: RecordId, rule_id: RecordId) -> dict:
        return await _one(
            self.pool,
            _RULE + f' WHERE r.organization_id=$1 AND r.id=$2 AND NOT r.deleted',
            organization_id,
            _uuid(rule_id),
        )

    async def save_rule(
        self,
        organization_id: RecordId,
        body: dict,
        rule_id: RecordId | None = None,
    ) -> dict:
        async with self.pool.acquire() as conn, conn.transaction():
            await _org_gate(conn, organization_id)
            if rule_id is not None:
                previous = await _one(
                    conn,
                    _RULE + ' WHERE r.id=$1 AND r.organization_id=$2 AND NOT r.deleted',
                    _uuid(rule_id),
                    organization_id,
                )
                if any(t['type'] == 'blackboard' for t in previous['targets']):
                    raise ValueError('Manage this rule in Blackboard')
            name, enabled, pattern, inputs = _rule_definition(body, 'ORGANIZATION')
            if not await conn.fetchval(
                'SELECT id FROM marie_runtime.organization WHERE id=$1 FOR SHARE',
                organization_id,
            ):
                raise LookupError('Organization not found')
            resolved = []
            for candidate, policy in inputs:
                if candidate['type'] == 'blackboard':
                    raise ValueError('Manage this rule in Blackboard')
                binding = await self.dispatch.validate_target(
                    candidate,
                    organization_id=organization_id,
                    conn=conn,
                )
                resolved.append({**binding, **policy})
            if rule_id is None:
                count = await conn.fetchval(
                    f'SELECT count(*) FROM {_DB}.event_rule WHERE organization_id=$1 AND NOT deleted',
                    organization_id,
                )
                if count >= 300:
                    raise ValueError('Organization rule quota reached')
                rule_id = await conn.fetchval(
                    f'''INSERT INTO {_DB}.event_rule(organization_id,name)
                    VALUES ($1,$2) RETURNING id''',
                    organization_id,
                    name,
                )
                revision = 1
            else:
                revision = await conn.fetchval(
                    f'''UPDATE {_DB}.event_rule SET name=$2,
                    revision=revision+1, updated_at=clock_timestamp() WHERE id=$1 RETURNING revision''',
                    rule_id,
                    name,
                )
            await _revision(
                conn,
                rule_id,
                revision,
                organization_id,
                enabled,
                pattern,
                resolved,
            )
            return await _one(conn, _RULE + ' WHERE r.id=$1', rule_id)

    async def _change(
        self,
        org: RecordId,
        rule_id: RecordId,
        enabled: bool,
        deleted: bool,
    ) -> dict:
        async with self.pool.acquire() as conn, conn.transaction():
            await _org_gate(conn, org)
            rule = await _one(
                conn,
                _RULE + f' WHERE r.id=$1 AND r.organization_id=$2 AND NOT r.deleted',
                _uuid(rule_id),
                org,
            )
            if any(t['type'] == 'blackboard' for t in rule['targets']):
                raise ValueError('Manage this rule in Blackboard')
            await conn.execute(
                f'UPDATE {_DB}.event_rule SET deleted=$2,revision=revision+1,updated_at=clock_timestamp() WHERE id=$1',
                rule_id,
                deleted,
            )
            await _revision(
                conn,
                rule_id,
                rule['revision'] + 1,
                org,
                enabled,
                rule['pattern'],
                rule['targets'],
            )
            return await _one(conn, _RULE + ' WHERE r.id=$1', rule_id)

    async def set_rule_enabled(
        self, org: RecordId, rule_id: RecordId, enabled: bool
    ) -> dict:
        if type(enabled) is not bool:
            raise ValueError('enabled must be boolean')
        return await self._change(org, rule_id, enabled, False)

    async def delete_rule(self, org: RecordId, rule_id: RecordId) -> dict:
        return await self._change(org, rule_id, False, True)

    async def _fanout(
        self, conn: AsyncPostgresConnection, event: dict, rule: dict, run_scope: str
    ) -> int:
        count = 0
        envelope = event['payload']
        subject = envelope.get('subject')
        for target in rule['targets']:
            lane = None
            if target.get('ordered', True) and subject is not None:
                lane = hashlib.sha256(
                    dumps([envelope['source'], subject], separators=(',', ':')).encode()
                ).hexdigest()
            status, reason = 'pending', None
            try:
                payload = transform_input(target, envelope)
            except (TypeError, ValueError, RecursionError):
                payload, status, reason = None, 'dead', 'invalid_input_mapping'
            row = await conn.fetchval(
                f'''INSERT INTO {_DB}.event_delivery
                (rule_id,revision,target_id,organization_id,event_id,event_log_id,
                 run_scope,order_key,block_on_dead,input,status,last_error,max_attempts,max_age_seconds)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                ON CONFLICT(rule_id,target_id,event_id,run_scope) DO NOTHING RETURNING id''',
                rule['id'],
                rule['revision'],
                target['id'],
                event['organization_id'],
                event['event_id'],
                event['event_log_id'],
                run_scope,
                lane,
                target.get('on_dead', 'block') == 'block',
                Jsonb(payload, dumps=dumps),
                status,
                reason,
                target.get('retry', {}).get('max_retries', 9) + 1,
                target.get('retry', {}).get('max_age_seconds', 86400),
            )
            count += row is not None
        return count

    async def match_pending(self) -> int:
        async with self.pool.acquire() as conn, conn.transaction():
            shards = await conn.fetch(
                f"""SELECT s.shard FROM generate_series(0,63) s(shard)
                CROSS JOIN LATERAL (SELECT event_log_id FROM {_DB}.event_bus_pending p
                    WHERE p.match_shard=s.shard ORDER BY p.event_log_id LIMIT 1) head
                ORDER BY head.event_log_id"""
            )
            for record in shards:
                shard = _first(record)
                if await conn.fetchval(
                    'SELECT pg_try_advisory_xact_lock(1070001,$1::int)', shard
                ):
                    break
            else:
                return 0
            events = await _rows(
                conn,
                f'''SELECT e.organization_id,e.event_id,e.event_log_id,e.payload
                FROM {_DB}.event_bus_pending p JOIN {_DB}.event_log e USING(event_log_id)
                WHERE p.match_shard=$1 ORDER BY p.event_log_id LIMIT {_BATCH} FOR UPDATE OF p''',
                shard,
            )
            total = matches = 0
            for event in events:
                rules = await _rows(
                    conn,
                    f'''SELECT r.id,v.revision,v.pattern,v.targets
                    FROM {_DB}.event_rule r CROSS JOIN LATERAL (
                        SELECT * FROM {_DB}.event_rule_revision s WHERE s.rule_id=r.id AND s.after_position<$2
                        ORDER BY s.after_position DESC,s.revision DESC LIMIT 1
                    ) v WHERE (r.organization_id=$1 OR ($1::uuid IS NULL AND r.organization_id IS NULL))
                        AND v.enabled''',
                    event['organization_id'],
                    event['event_log_id'],
                )
                for rule in rules:
                    if _matches(rule['pattern'], event['payload']):
                        matches += 1
                        total += await self._fanout(conn, event, rule, 'live')
            if events:
                await conn.execute(
                    f'DELETE FROM {_DB}.event_bus_pending WHERE event_log_id=ANY($1::bigint[])',
                    [e['event_log_id'] for e in events],
                )
            if total:
                await conn.execute("SELECT pg_notify('event_delivery','{}')")
        _MATCHES.add(matches)
        return len(events)

    async def claim(self) -> dict | None:
        async with self.pool.acquire() as conn, conn.transaction():
            # Serialize short claim decisions across replicas so the concurrency limit
            # and the lane predecessor predicate include the preceding claim.
            if not await conn.fetchval(
                "SELECT pg_try_advisory_xact_lock(hashtextextended('marie:event-claim',0))"
            ):
                return None
            await conn.execute(
                f'''WITH expired AS (
                UPDATE {_DB}.event_delivery SET status=CASE WHEN attempts>=max_attempts OR retry_deadline<=now()
                    THEN 'dead' ELSE 'retrying' END, exhausted_limit=CASE WHEN attempts>=max_attempts THEN 'attempts'
                    WHEN retry_deadline<=now() THEN 'age' END, lease_token=NULL,lease_until=NULL,next_attempt_at=now(),last_error='lease expired'
                WHERE status='in_flight' AND lease_until<=now() RETURNING id,total_attempts)
                UPDATE {_DB}.event_delivery_attempt a SET outcome='lease_expired',error='lease expired',finished_at=now()
                FROM expired x WHERE a.delivery_id=x.id AND a.number=x.total_attempts AND a.finished_at IS NULL'''
            )
            await conn.execute(
                f'''UPDATE {_DB}.event_delivery SET status='dead',last_error='retry_deadline_exceeded',exhausted_limit='age'
                WHERE status IN ('pending','retrying') AND retry_deadline<=now()'''
            )
            row = await conn.fetchval(
                f'''WITH due AS (
                SELECT d.id FROM {_DB}.event_delivery d
                CROSS JOIN {DELIVERY_LOOKUP}
                WHERE d.status IN ('pending','retrying') AND d.next_attempt_at<=now()
                AND (hydrated.target->>'delivery_fabric' IS NULL OR hydrated.target->>'delivery_fabric'=$1::text)
                AND (d.organization_id IS NULL
                    OR EXISTS (SELECT FROM marie_runtime.organization o WHERE o.id=d.organization_id))
                AND CASE WHEN d.organization_id IS NULL THEN
                    (SELECT count(*) FROM {_DB}.event_delivery d CROSS JOIN {DELIVERY_LOOKUP}
                     WHERE d.organization_id IS NULL AND hydrated.target->>'delivery_fabric'=$1 AND d.status='in_flight')
                    ELSE (SELECT count(*) FROM {_DB}.event_delivery busy WHERE busy.organization_id=d.organization_id
                        AND busy.status='in_flight') END < 20
                AND (d.order_key IS NULL OR NOT EXISTS (SELECT FROM {_DB}.event_delivery prior
                    WHERE (prior.rule_id,prior.target_id,prior.run_scope,prior.order_key)
                        =(d.rule_id,d.target_id,d.run_scope,d.order_key)
                    AND prior.event_log_id<d.event_log_id AND (prior.status IN ('pending','retrying','in_flight')
                    OR (prior.status='dead' AND prior.block_on_dead))))
                ORDER BY d.next_attempt_at,d.event_log_id,d.id LIMIT 1 FOR UPDATE OF d SKIP LOCKED
                ) UPDATE {_DB}.event_delivery d SET status='in_flight',attempts=attempts+1,total_attempts=total_attempts+1,
                  retry_started_at=COALESCE(d.retry_started_at,now()),
                  lease_token=gen_random_uuid(),lease_until=now()+interval '2 minutes' FROM due
                  WHERE d.id=due.id RETURNING d.id''',
                getattr(self.dispatch, 'fabric', None),
            )
            if row is None:
                return None
            row = loads(
                await conn.fetchval(
                    f'''SELECT (to_jsonb(hydrated) || jsonb_build_object(
                    'scope',{_DB}.event_owner_scope(d.organization_id),'bus','default'))::text
                    FROM {_DB}.event_delivery d CROSS JOIN {DELIVERY_LOOKUP} WHERE d.id=$1''',
                    row,
                )
            )
            await conn.execute(
                f'INSERT INTO {_DB}.event_delivery_attempt(delivery_id,number) VALUES ($1,$2)',
                row['id'],
                row['total_attempts'],
            )
            return row

    async def _finish(
        self, row: dict, receipt: Any = None, error: Exception | None = None
    ) -> bool:
        delay = random.uniform(0.5, 1) * min(300, 2 ** min(row['attempts'] - 1, 10))
        permanent = error is not None and (getattr(error, 'retryable', True) is False)
        # Dispatcher error text may contain request details, URLs or credentials.
        category = type(error).__name__ if error is not None else None
        code = getattr(error, 'status_code', None) or getattr(
            error, 'target_code', None
        )
        if not isinstance(code, (int, str)) or len(str(code)) > 64:
            code = None
        if (
            error is None
            and row.get('target', {}).get('type') == 'http'
            and isinstance(receipt, dict)
        ):
            status_code = receipt.get('status')
            if isinstance(status_code, int) and 200 <= status_code < 300:
                code = status_code
        async with self.pool.acquire() as conn, conn.transaction():
            status = await conn.fetchval(
                f'''UPDATE {_DB}.event_delivery SET status=CASE
                WHEN $3::text IS NULL THEN 'succeeded'
                WHEN $4 OR attempts>=max_attempts OR retry_deadline<=now() THEN 'dead' ELSE 'retrying' END,
                target_code=$7,exhausted_limit=CASE WHEN $3::text IS NULL OR $4 THEN NULL
                   WHEN attempts>=max_attempts THEN 'attempts' WHEN retry_deadline<=now() THEN 'age' END,
                completed_at=CASE WHEN $3::text IS NULL THEN now() ELSE NULL END,
                receipt=COALESCE($5::jsonb,receipt),last_error=$3,lease_token=NULL,lease_until=NULL,
                next_attempt_at=now()+($6::float * interval '1 second')
                WHERE id=$1 AND status='in_flight' AND lease_token=$2 RETURNING status''',
                row['id'],
                row['lease_token'],
                category,
                permanent,
                Jsonb(receipt, dumps=dumps) if error is None else None,
                delay,
                str(code) if code is not None else None,
            )
            if status:
                await conn.execute(
                    f'''UPDATE {_DB}.event_delivery_attempt SET finished_at=now(),outcome=$3,error=$4,target_code=$5
                    WHERE delivery_id=$1 AND number=$2''',
                    row['id'],
                    row['total_attempts'],
                    status,
                    category,
                    str(code) if code is not None else None,
                )
                await conn.execute("SELECT pg_notify('event_delivery','{}')")
        if status:
            _ATTEMPTS.add(1, {'target_type': row['target']['type'], 'outcome': status})
        return status is not None

    async def deliver(self, row: dict) -> None:
        target = {
            k: v
            for k, v in row['target'].items()
            if k not in ('on_dead', 'ordered', 'retry')
        }
        started = time.monotonic()
        try:
            async with asyncio.timeout(60):
                receipt = await self.dispatch(
                    row['id'],
                    target,
                    row['event'],
                    row['input'],
                    organization_id=row['organization_id'],
                )
        except Exception as exc:
            await self._finish(row, error=exc)
        else:
            await self._finish(row, receipt)
        finally:
            _TARGET_SECONDS.record(
                time.monotonic() - started, {'target_type': target['type']}
            )

    async def match_private_boards(self) -> int:
        """Hand off a locked prefix of each private case without public delivery or replay."""
        fabric = getattr(self.dispatch, 'fabric', None)
        if not fabric:
            return 0
        async with self.pool.acquire() as conn, conn.transaction():
            # Gateways can run without Studio or without access to its case table.
            if not await conn.fetchval(
                """SELECT EXISTS (
                   SELECT FROM pg_class c JOIN pg_namespace n ON c.relnamespace=n.oid
                   WHERE n.nspname='marie_studio' AND c.relname='agent_boards'
                     AND has_schema_privilege(n.oid,'USAGE')
                     AND has_table_privilege(c.oid,'SELECT')
                     AND has_table_privilege(c.oid,'UPDATE'))"""
            ):
                return 0
            # Posts and their events commit together. An append beyond 'through'
            # is outstanding work, even after the final agent session finishes.
            cases = await _rows(
                conn,
                """SELECT id, board#>'{config,participants}' AS participants,
                       jsonb_array_length(board->'entries') AS through,
                       (SELECT jsonb_agg(jsonb_build_object(
                           'position',pos,'sequence',post->'sequence','id',post->'id',
                           'author',post->'author','kind',post->'kind','key',post->'key',
                           'event',post->'event'))
                        FROM jsonb_array_elements(board->'entries') WITH ORDINALITY p(post,pos)
                        WHERE pos > (board#>>'{routing,through}')::int) AS posts
                   FROM marie_studio.agent_boards
                   WHERE next_check IS NOT NULL AND state='open'
                     AND board#>>'{config,groupId}'=$1 AND board#>>'{config,protocol}'='events'
                     AND board ? 'routing' AND NOT (board->'routing' ? 'failed')
                     AND (board->>'deadline')::bigint > extract(epoch FROM clock_timestamp())*1000
                     AND jsonb_array_length(board->'entries') > (board#>>'{routing,through}')::int
                   ORDER BY next_check,id LIMIT $2 FOR UPDATE SKIP LOCKED""",
                fabric,
                _BOARD_BATCH,
            )
            for case in cases:
                try:
                    decisions = recipients(case)
                except (KeyError, TypeError, ValueError):
                    # A corrupt event cannot authorize a turn or block other cases.
                    patch = {'failed': True}
                    decisions = {}
                else:
                    patch = {'through': case['through']}
                await conn.execute(
                    """UPDATE marie_studio.agent_boards
                       SET board=jsonb_set(board,'{routing}',(board->'routing') || $2::jsonb ||
                           jsonb_build_object('recipients',(board#>'{routing,recipients}') || $3::jsonb)),
                           next_check=clock_timestamp(), updated_at=clock_timestamp()
                       WHERE id=$1""",
                    case['id'],
                    Jsonb(patch),
                    Jsonb(decisions),
                )
            return len(cases)

    async def run(self) -> None:
        running = set()
        next_board_scan = 0.0
        board_scan_ok = True

        def done(task: asyncio.Task) -> None:
            running.discard(task)
            if not task.cancelled() and (error := task.exception()) is not None:
                _LOG.error(
                    'Event delivery processing failed',
                    exc_info=(type(error), error, error.__traceback__),
                )
            self._wake.set()

        try:
            while not self._stopped:
                self._wake.clear()
                cycle_ok = True
                processed = replay = False
                try:
                    processed = await self.match_pending()
                except Exception:
                    cycle_ok = False
                    _LOG.exception('Event matching failed')
                try:
                    replay = await self._advance_replay()
                except Exception:
                    cycle_ok = False
                    _LOG.exception('Event replay failed')
                try:
                    while len(running) < self.concurrency and not self._stopped:
                        row = await self.claim()
                        if row is None:
                            break
                        task = asyncio.create_task(self.deliver(row))
                        running.add(task)
                        task.add_done_callback(done)
                except Exception:
                    cycle_ok = False
                    _LOG.exception('Event delivery claim failed')
                if time.monotonic() >= next_board_scan:
                    next_board_scan = time.monotonic() + self.poll_seconds
                    try:
                        if await self.match_private_boards() == _BOARD_BATCH:
                            next_board_scan = 0.0
                            processed = True
                        board_scan_ok = True
                    except Exception as exc:
                        board_scan_ok = False
                        # Avoid including query parameters or private event data in logs.
                        _LOG.error(
                            'Private board matching failed (%s)', type(exc).__name__
                        )
                if cycle_ok and board_scan_ok:
                    # A successful empty scan is progress even on a quiet bus.
                    self.last_success_at = time.time()
                if processed or replay:
                    continue
                if not self._stopped:
                    try:
                        await asyncio.wait_for(self._wake.wait(), self.poll_seconds)
                    except TimeoutError:
                        pass
        finally:
            # Cancellation never acknowledges an unfinished external effect. A new
            # worker reconciles the same delivery ID after its lease expires.
            pending = list(running)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def deliveries(
        self,
        org: RecordId,
        rule_id: RecordId | None = None,
        *,
        dead_only: bool = False,
        limit: int = 100,
        event_id: RecordId | None = None,
        delivery_id: RecordId | None = None,
    ) -> list[dict]:
        records = await _rows(
            self.pool,
            f'''SELECT d.*, 'ORGANIZATION' AS scope,'default' AS bus,COALESCE((
            SELECT jsonb_agg(to_jsonb(a) ORDER BY number) FROM {_DB}.event_delivery_attempt a WHERE a.delivery_id=d.id
            ),'[]') AS attempt_history, COALESCE((SELECT jsonb_agg(to_jsonb(o) ORDER BY created_at)
            FROM {_DB}.event_delivery_disposition o WHERE o.delivery_id=d.id),'[]') AS dispositions FROM {_DB}.event_delivery_readable d WHERE organization_id=$1
            AND ($2::uuid IS NULL OR rule_id=$2) AND (NOT $3::boolean OR status='dead')
            AND ($5::uuid IS NULL OR event_id=$5) AND ($6::uuid IS NULL OR id=$6) ORDER BY created_at DESC,id LIMIT $4''',
            org,
            _uuid(rule_id) if rule_id else None,
            dead_only,
            _limit(limit),
            _uuid(event_id) if event_id else None,
            _uuid(delivery_id) if delivery_id else None,
        )
        for record in records:
            record.pop('lease_token', None)
        return records

    async def delivery_detail(self, org: RecordId, delivery_id: RecordId) -> dict:
        records = await self.deliveries(org, delivery_id=_uuid(delivery_id), limit=1)
        if not records:
            raise LookupError('Delivery not found')
        return records[0]

    async def _disposition(
        self,
        org: RecordId,
        delivery_id: RecordId,
        action: str,
        operator: str | None,
        request_id: str | None,
    ) -> dict:
        async with self.pool.acquire() as conn, conn.transaction():
            row = await _one(
                conn,
                f"""{_DELIVERY_FOR_UPDATE} JOIN {_DB}.event_rule r ON r.id=d.rule_id
                WHERE d.id=$1 AND d.organization_id=$2
                FOR UPDATE OF d""",
                _uuid(delivery_id),
                org,
            )
            return await _apply_disposition(conn, row, action, operator, request_id)

    async def redrive(
        self,
        org: RecordId,
        delivery_id: RecordId,
        *,
        operator: str | None = None,
        request_id: str | None = None,
    ) -> dict:
        return await self._disposition(
            org, delivery_id, 'pending', operator, request_id
        )

    async def skip(
        self,
        org: RecordId,
        delivery_id: RecordId,
        *,
        operator: str | None = None,
        request_id: str | None = None,
    ) -> dict:
        return await self._disposition(
            org, delivery_id, 'skipped', operator, request_id
        )

    async def replay(self, org: RecordId, rule_id: RecordId, body: dict) -> dict:
        if not isinstance(body, dict) or set(body) - {
            'from',
            'to',
            'request_id',
            'dedupe_against_original',
            'dry_run',
        }:
            raise ValueError('Unsupported replay property')
        low, high = body.get('from'), body.get('to')
        _replay_range(low, high)
        dry = body.get('dry_run', False)
        gaps = body.get('dedupe_against_original', False)
        if type(dry) is not bool or type(gaps) is not bool:
            raise ValueError('Replay options must be boolean')
        request_id = body.get('request_id')
        if not dry and (
            not isinstance(request_id, str) or not 1 <= len(request_id) <= 128
        ):
            raise ValueError(
                'A stable replay request_id (1 to 128 characters) is required'
            )
        parameters = {
            'from': body['from'],
            'to': body['to'],
            'dedupe_against_original': gaps,
        }
        if dry:
            async with self.pool.acquire() as conn, conn.transaction():
                await conn.execute(
                    'SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY'
                )
                rule = await _one(
                    conn,
                    _RULE
                    + f' WHERE r.id=$1 AND r.organization_id=$2 AND NOT r.deleted AND {_ACTIVE_OWNER}',
                    _uuid(rule_id),
                    org,
                )
                position, matched, sample = 0, 0, []
                while True:
                    events = await self._replay_page(
                        conn, rule, parameters, position, 2**63 - 1, lock=False
                    )
                    for event in events:
                        if _matches(rule['pattern'], event['payload']):
                            matched += 1
                            if len(sample) < 10:
                                sample.append(event['payload'])
                    if len(events) < _BATCH:
                        break
                    position = events[-1]['event_log_id']
                return {'dry_run': True, 'matched': matched, 'sample': sample}

        async with self.pool.acquire() as conn, conn.transaction():
            # Fence in-flight publishers only while capturing the upper bound and
            # revision. Replay pages commit independently of subsequent publishers.
            await _org_gate(conn, org)
            previous = await _rows(
                conn,
                f'''SELECT p.* FROM {_DB}.event_replay p JOIN {_DB}.event_rule r ON p.rule_id=r.id
                WHERE p.rule_id=$1 AND p.request_id=$2 AND r.organization_id=$3''',
                rule_id,
                request_id,
                org,
            )
            if previous:
                if previous[0]['parameters'] != parameters:
                    raise ValueError(
                        'Replay request_id was already used with different parameters'
                    )
                return previous[0]
            rule = await _one(
                conn,
                _RULE
                + f' WHERE r.id=$1 AND r.organization_id=$2 AND NOT r.deleted AND {_ACTIVE_OWNER}',
                _uuid(rule_id),
                org,
            )
            replay_id = await conn.fetchval(
                f'''INSERT INTO {_DB}.event_replay
                (rule_id,request_id,parameters,revision,status,through_position)
                SELECT $1,$2,$3,$4,'running',COALESCE(MAX(event_log_id),0)
                FROM {_DB}.event_bus_receipt WHERE organization_id=$5 RETURNING id''',
                rule_id,
                request_id,
                Jsonb(parameters, dumps=dumps),
                rule['revision'],
                org,
            )
            await conn.execute("SELECT pg_notify('event_delivery','{}')")
        await self._advance_replay(replay_id)
        return await self.get_replay(org, replay_id)

    async def _replay_page(
        self,
        conn: AsyncPostgresConnection,
        rule: dict,
        params: dict,
        position: int,
        high_water: int,
        *,
        lock: bool,
    ) -> list[dict]:
        predicate, low, high = _replay_range(params['from'], params['to'])
        # The receipt lock coordinates archive moves and expiry. Payloads are
        # re-read in a new statement after the lock to include concurrent moves.
        receipts = await _rows(
            conn,
            f'''SELECT e.event_log_id FROM {_DB}.event_bus_receipt r JOIN {_DB}.event_bus_readable e USING(event_log_id)
            WHERE e.organization_id=$1
            AND e.event_log_id>$2 AND e.event_log_id<=$5 AND {predicate}
            ORDER BY e.event_log_id LIMIT {_BATCH}
            {"FOR SHARE OF r" if lock else ""}''',
            rule['organization_id'],
            position,
            low,
            high,
            high_water,
        )
        if not receipts:
            return []
        return await _rows(
            conn,
            f'''SELECT e.* FROM {_DB}.event_bus_readable e
            WHERE e.organization_id=$1 AND e.event_log_id=ANY($2::bigint[]) ORDER BY e.event_log_id''',
            rule['organization_id'],
            [row['event_log_id'] for row in receipts],
        )

    async def _advance_replay(self, replay_id: RecordId | None = None) -> bool:
        async with self.pool.acquire() as conn, conn.transaction():
            pages = await _rows(
                conn,
                f'''SELECT p.*,r.organization_id,v.pattern,v.targets
                FROM {_DB}.event_replay p JOIN {_DB}.event_rule r ON r.id=p.rule_id
                JOIN {_DB}.event_rule_revision v ON v.rule_id=r.id AND v.revision=p.revision
                WHERE p.status='running' AND ($1::uuid IS NULL OR p.id=$1) AND {_ACTIVE_OWNER}
                ORDER BY p.created_at,p.id LIMIT 1 FOR UPDATE OF p SKIP LOCKED''',
                replay_id,
            )
            if not pages:
                return False
            page = pages[0]
            rule = {**page, 'id': page['rule_id']}
            events = await self._replay_page(
                conn,
                rule,
                page['parameters'],
                page['cursor_position'],
                page['through_position'],
                lock=True,
            )
            scope = (
                'live'
                if page['parameters']['dedupe_against_original']
                else f"replay:{page['id']}"
            )
            matched = created = 0
            for event in events:
                if _matches(rule['pattern'], event['payload']):
                    matched += 1
                    created += await self._fanout(conn, event, rule, scope)
            await conn.execute(
                f'''UPDATE {_DB}.event_replay SET matched=matched+$2,created_deliveries=created_deliveries+$3,
                cursor_position=$4,status=$5 WHERE id=$1''',
                page['id'],
                matched,
                created,
                events[-1]['event_log_id'] if events else page['cursor_position'],
                'completed' if len(events) < _BATCH else 'running',
            )
            if created:
                await conn.execute("SELECT pg_notify('event_delivery','{}')")
            return True

    async def list_replays(
        self, org: RecordId, rule_id: RecordId | None = None
    ) -> list[dict]:
        return await _rows(
            self.pool,
            f'''SELECT p.* FROM {_DB}.event_replay p JOIN {_DB}.event_rule r ON p.rule_id=r.id
            WHERE r.organization_id=$1 AND ($2::uuid IS NULL OR r.id=$2) ORDER BY p.created_at DESC LIMIT 100''',
            org,
            _uuid(rule_id) if rule_id else None,
        )

    async def get_replay(self, org: RecordId, replay_id: RecordId) -> dict:
        return await _one(
            self.pool,
            f'''SELECT p.* FROM {_DB}.event_replay p JOIN {_DB}.event_rule r ON p.rule_id=r.id
            WHERE r.organization_id=$1 AND p.id=$2''',
            org,
            _uuid(replay_id),
        )
