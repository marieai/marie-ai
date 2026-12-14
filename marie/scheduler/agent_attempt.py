"""Authorize scheduled isolated execution across worker nodes and backends."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


async def authorize_attempt(
    pool: AsyncPostgresConnectionPool,
    schema: str,
    job: str,
    attempt: str,
    owner: str,
    *,
    task_digest: str,
    node: str,
    profile: str,
    claim: bool,
    workload: str | None = None,
) -> bool:
    """Claim a fresh attempt once across all hosts or revalidate its existing claim."""
    if not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*', schema):
        raise ValueError('Invalid scheduler schema')
    binding = """a.job_id=j.id AND a.run_attempt_id=j.run_attempt_id AND a.run_owner=j.run_owner
        AND j.id=%s::uuid AND j.run_attempt_id=%s::uuid AND j.run_owner=%s
        AND j.sandbox IS NULL AND j.state='active' AND j.run_lease_expires_at > clock_timestamp()
        AND a.terminal_at IS NULL AND a.recovery_at IS NULL AND a.executor='agent_executor'
        AND j.data->'metadata'->>'on'='agent_executor://agent/execute'
        AND jsonb_typeof(j.data->'metadata'->'op_params'->'task')='string'
        AND encode(sha256(convert_to(j.data->'metadata'->'op_params'->>'task', 'UTF8')), 'hex')=%s"""
    provider = 'firecracker' if workload is None else 'strands_box'
    args = [job, attempt, owner, task_digest]
    if workload is not None:
        binding += """ AND COALESCE(j.data->'metadata'->'op_params'->'workload','"default"'::jsonb)=to_jsonb(%s::text)
            AND ((j.data->'metadata'->'op_params') - ARRAY['task','store_response','workload']::text[])='{}'::jsonb"""
        args.append(workload)
    else:
        binding += " AND NOT ((j.data->'metadata'->'op_params') ? 'workload')"
    if claim:
        query = f"""UPDATE {schema}.job_attempt a SET metadata=jsonb_set(a.metadata, '{{{provider}}}',
                    jsonb_build_object('node', %s::text, 'profile', %s::text))
                FROM {schema}.job j WHERE {binding}
                AND NOT (a.metadata ?| ARRAY['firecracker','strands_box','sandbox'])
                RETURNING true"""
        return await pool.fetchval(query, node, profile, *args) is True
    query = f"""SELECT EXISTS(SELECT FROM {schema}.job j, {schema}.job_attempt a
                WHERE {binding} AND a.metadata->'{provider}'->>'node'=%s
                AND a.metadata->'{provider}'->>'profile'=%s)"""
    return await pool.fetchval(query, *args, node, profile) is True
