"""Run one approved organization log window through a private Vector sidecar."""

import asyncio
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

import httpx
from docarray import DocList
from docarray.documents import TextDoc
from pydantic import BaseModel, ConfigDict, Field

from marie.executor.marie_executor import MarieExecutor
from marie.runtime import requests
from marie.sensors.definitions.schedule_sensor import schedule_occurrence
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

# Match Studio's qualified organization reader contract and schema-manifest.json.
SCHEMA_HASH = 'c1ff7ac46fad852748800d70a1de3c61715dbad7b915ff4d55c3284d92263b3c'
MAX_ROWS = 10000
MAX_BYTES = 8 * 1024 * 1024

# The sensor receipt belongs to the submission (dag_id), not the child job.
AUTHORIZATION = """
SELECT j.data, s.config, r.id, r.principal, r.revision, r.secret_ref, r.qualification_ref
FROM marie_scheduler.job j
JOIN marie_scheduler.sensor_run_key k ON k.job_id=j.dag_id AND k.run_key=j.data->>'run_key'
JOIN marie_scheduler.sensor s ON s.id=k.sensor_id
JOIN marie_studio.organization_telemetry_readers r ON r.organization_id=$5
WHERE j.id=$1 AND j.run_attempt_id=$2 AND j.run_owner=$3
  AND j.state='active' AND j.run_lease_expires_at>clock_timestamp()
  AND s.id=$4 AND s.status='active' AND s.sensor_type='schedule'
  AND s.target_job_name='observability_log_query'
  AND NOT EXISTS (
    SELECT 1 FROM marie_studio.organization_telemetry_readers other
    WHERE other.organization_id=r.organization_id AND other.state='active' AND other.id<>r.id
  )
  AND r.state='active' AND r.desired_state='enabled' AND r.schema_hash=$6
  AND r.revision>0 AND r.verified_at<=clock_timestamp()
  AND r.qualified_until>clock_timestamp()
  AND r.qualified_until<=r.verified_at+interval '5 minutes'
  AND r.qualification_ref ~ '^[a-f0-9]{64}$'
  AND r.secret_ref ~ '^secrets:[a-zA-Z0-9_./-]{1,240}$'
"""


class QuerySource(BaseModel):
    """Validated form of the Studio scheduled query source."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    type: Literal['scheduled_query']
    stream: Literal['logs', 'error_logs']
    service: str = Field(max_length=128, pattern=r'^[a-zA-Z0-9_./:@ -]*$')
    cron: str = Field(max_length=120, pattern=r'^[0-9*,/ -]+$')
    timezone: str
    window_minutes: int = Field(alias='windowMinutes', ge=1, le=10080)
    delay_minutes: int = Field(alias='delayMinutes', ge=0, le=1440)


class Deployment(BaseModel):
    """Read only from the operator-mounted bundle, never from job parameters."""

    model_config = ConfigDict(extra='forbid', frozen=True)
    organization_id: UUID
    pipeline: str = Field(pattern=r'^[a-z][a-z0-9_]{0,79}$')
    revision: str = Field(pattern=r'^[0-9a-f]{64}$')
    source: QuerySource


class LogRow(BaseModel):
    """Only the fields in Studio's query preview may reach VRL."""

    model_config = ConfigDict(extra='forbid', strict=True)
    service_name: str
    severity_text: str
    attributes: dict[Literal['route', 'event.id', 'duration_ms'], str]


async def _read_window(
    client: httpx.AsyncClient,
    url: str,
    auth: tuple[str, str],
    deployment: Deployment,
    scheduled_ms: int,
) -> list[LogRow]:
    source = deployment.source
    end = scheduled_ms - source.delay_minutes * 60000
    # Keep in sync with scheduledLogQuery in @marie/config. Apply an additional
    # organization predicate even though the reader is subject to row policies.
    sql = f"""SELECT ServiceName AS service_name, SeverityText AS severity_text,
        mapFilter((k, v) -> k IN ('route', 'event.id', 'duration_ms'), LogAttributes) AS attributes
        FROM workspace_query.{source.stream}
        WHERE organization_id = {{org:String}}
          AND identity_state = 'verified' AND identity_version = 1
          AND throwIf(currentUser() != {{reader:String}} OR getSetting('readonly') != 1
            OR getSetting('result_overflow_mode') != 'throw'
            OR getSetting('read_overflow_mode') != 'throw'
            OR getSetting('timeout_overflow_mode') != 'throw'
            OR getSetting('max_execution_time') != 30 OR getSetting('log_queries') != 0) = 0
          AND Timestamp >= fromUnixTimestamp64Milli({{start_ms:Int64}})
          AND Timestamp < fromUnixTimestamp64Milli({{end_ms:Int64}})
          AND positionCaseInsensitive(ServiceName, {{service:String}}) > 0
        ORDER BY Timestamp DESC LIMIT {MAX_ROWS + 1} FORMAT JSON"""
    params = {
        'param_reader': auth[0],
        'param_org': str(deployment.organization_id),
        'param_start_ms': end - source.window_minutes * 60000,
        'param_end_ms': end,
        'param_service': source.service,
        'wait_end_of_query': 1,
    }
    body = bytearray()
    async with client.stream(
        'POST', url, params=params, content=sql, auth=auth
    ) as response:
        if response.status_code != 200:
            raise RuntimeError('Organization log query failed')
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > MAX_BYTES:
                raise RuntimeError('Log window exceeds byte limit')
            body.extend(chunk)
    try:
        result = json.loads(body)
        rows = result['data']
        if (
            not isinstance(rows, list)
            or result['rows'] != len(rows)
            or len(rows) > MAX_ROWS
            or 'exception' in result
            or result.get('rows_before_limit_at_least', len(rows)) > len(rows)
        ):
            raise ValueError
        return [LogRow.model_validate(row) for row in rows]
    except (KeyError, TypeError, ValueError):
        raise RuntimeError('Incomplete or invalid log window') from None


def _envelopes(
    rows: list[LogRow], deployment: Deployment, scheduled_ms: int
) -> list[bytes]:
    # Identical projected records must retain their multiplicity. A different
    # ordering of tied timestamps on retry must yield the same set of IDs.
    counts: Counter[str] = Counter()
    result = []
    prefix = f'{deployment.organization_id}/{deployment.pipeline}/{deployment.revision}/{scheduled_ms}'
    for row in rows:
        event = row.model_dump()
        digest = sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()
        counts[digest] += 1
        key = sha256(f'{prefix}/{digest}/{counts[digest]}'.encode()).hexdigest()
        result.append(
            json.dumps(
                dict(event=event, delivery_id=key, scheduled_ms=scheduled_ms)
            ).encode()
            + b'\n'
        )
    return result


class ScheduledLogs:
    """Authorize every read and batch against live scheduler and reader state."""

    def __init__(
        self,
        pool: AsyncPostgresConnectionPool,
        sensor_id: UUID,
        deployment: Deployment,
        clickhouse_url: str,
        reader_file: Path,
        ingress_file: Path,
    ) -> None:
        url = httpx.URL(clickhouse_url)
        if (
            url.userinfo
            or url.query
            or url.fragment
            or url.path != '/'
            or not url.host
            or not (
                url.scheme == 'https'
                or (url.scheme == 'http' and url.host == '127.0.0.1')
            )
        ):
            raise ValueError('Expected a private HTTPS ClickHouse origin')
        self.pool = pool
        self.sensor_id = sensor_id
        self.deployment = deployment
        self.clickhouse_url = clickhouse_url
        self.reader_file = reader_file
        self.ingress_file = ingress_file

    async def _authorize(
        self, parameters: dict[str, Any]
    ) -> tuple[int, str, UUID, str, str]:
        deployment = self.deployment
        source = deployment.source
        try:
            job_id = UUID(parameters['job_id'])
            attempt = UUID(parameters['run_attempt_id'])
            owner = parameters['run_owner']
        except (ValueError, KeyError, TypeError, AttributeError):
            raise PermissionError('Scheduler lease required') from None
        row = await self.pool.fetchrow(
            AUTHORIZATION,
            job_id,
            attempt,
            owner,
            self.sensor_id,
            deployment.organization_id,
            SCHEMA_HASH,
        )
        if not row:
            raise PermissionError('Schedule, lease or organization reader unavailable')
        principal = (
            'orgq_'
            + sha256(
                f'{deployment.organization_id}/{row["revision"]}'.encode()
            ).hexdigest()[:32]
        )
        config, job = row['config'], row['data']
        run = job.get('run_config')
        if not isinstance(run, dict) or not isinstance(job.get('metadata'), dict):
            raise PermissionError('Invalid scheduler envelope')
        binding = deployment.model_dump(mode='json', exclude={'source'})
        scheduled_at = run.get('scheduled_at')
        if (
            row['principal'] != principal
            or config.get('run_config') != binding
            or config.get('cron') != source.cron
            or config.get('timezone') != source.timezone
            or job.get('metadata', {}).get('planner') != 'observability_log_query'
            or job.get('sensor_id') != str(self.sensor_id)
            or job.get('trigger') != 'schedule'
            or any(run.get(key) != value for key, value in binding.items())
            or run.get('cron') != source.cron
            or not isinstance(scheduled_at, str)
            or job.get('run_key') != f'schedule:{self.sensor_id}:{scheduled_at}'
        ):
            raise PermissionError('Unapproved log schedule')
        try:
            tick = datetime.fromisoformat(scheduled_at)
        except ValueError:
            raise PermissionError('Invalid occurrence') from None
        if (
            tick.utcoffset() != timedelta(0)
            or tick > datetime.now(timezone.utc)
            or schedule_occurrence(
                source.cron,
                ZoneInfo(source.timezone),
                tick + timedelta(microseconds=1),
                previous=True,
            )
            != tick
        ):
            raise PermissionError('Invalid scheduled occurrence')
        return (
            int(tick.timestamp()) * 1000,
            principal,
            row['id'],
            row['secret_ref'],
            row['qualification_ref'],
        )

    async def run(
        self, parameters: dict[str, Any], client: httpx.AsyncClient
    ) -> dict[str, Any]:
        """Read the complete bounded window before sending any rows to Vector."""
        authorization = await self._authorize(parameters)
        scheduled_ms, principal = authorization[:2]
        reader = json.loads(self.reader_file.read_bytes())
        ingress = self.ingress_file.read_text().rstrip()
        password = reader.get('password')
        if not ingress or not password or reader.get('secret_ref') != authorization[3]:
            raise PermissionError(
                'Organization reader or Vector credential unavailable'
            )
        deployment = self.deployment
        url = f'http://127.0.0.1:8687/windows/{deployment.organization_id}/{deployment.pipeline}/{deployment.revision}'
        try:
            rows = await _read_window(
                client,
                self.clickhouse_url,
                (principal, password),
                deployment,
                scheduled_ms,
            )
            lines = _envelopes(rows, deployment, scheduled_ms)
            if await self._authorize(parameters) != authorization:
                raise PermissionError('Log authorization changed')
            for start in range(0, len(lines), 500):
                ack = await client.post(
                    url,
                    content=b''.join(lines[start : start + 500]),
                    auth=('executor', ingress),
                    headers={'Content-Type': 'application/x-ndjson'},
                )
                if not ack.is_success:
                    raise RuntimeError('Vector rejected log batch')
                if await self._authorize(parameters) != authorization:
                    raise PermissionError('Log authorization changed')
        except httpx.HTTPError:
            raise RuntimeError('Log pipeline transport failed') from None
        return {
            'scheduled_ms': scheduled_ms,
            'submitted_rows': len(rows),
            'revision': deployment.revision,
        }


class ObservabilityExecutor(MarieExecutor):
    """CPU executor for a single reviewed schedule and private Vector sidecar."""

    def __init__(
        self,
        deployment_file: str,
        sensor_id: str,
        clickhouse_url: str,
        reader_file: str,
        ingress_file: str,
        storage: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._postgres = storage['psql']
        self._lock = asyncio.Lock()
        self._pool = AsyncPostgresConnectionPool()
        self._logs = ScheduledLogs(
            self._pool,
            UUID(sensor_id),
            Deployment.model_validate_json(Path(deployment_file).read_bytes()),
            clickhouse_url,
            Path(reader_file),
            Path(ingress_file),
        )

    @requests(on='/run_pipeline')
    async def run_pipeline(
        self, docs: DocList[TextDoc], parameters: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """Execute a scheduler-owned window and return counts only."""
        async with self._lock:
            await self._pool.initialize(self._postgres, autocommit=True)
        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            return await self._logs.run(parameters, client)

    async def close(self) -> None:
        """Release the executor's PostgreSQL pool."""
        await self._pool.close()
