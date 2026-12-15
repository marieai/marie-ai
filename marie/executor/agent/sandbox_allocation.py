"""Use the scheduler's job and attempt rows to authorize isolated execution."""

from __future__ import annotations

import re
from uuid import UUID

from psycopg.types.json import Jsonb

from deploy.marie_sandbox.protocol import model_name
from deploy.marie_sandbox.tool_contract import step_ids
from deploy.marie_sandbox.workload_contract import contract_for
from marie.executor.agent.sandbox_contracts import (
    APPLICATION,
    EXTRACT,
    ROUTES,
    Binding,
    Claim,
    ClaimInput,
)
from marie.scheduler.attempt_store import AttemptStore, digest
from marie.storage.database.postgres_pool import AsyncPostgresConnection as Tx


class Busy(Exception):
    """A proven rejection before ticket adoption or launch."""


def snapshot(data: dict) -> tuple[str, str]:
    """Bind only immutable dispatch fields, ignoring transient transport details."""
    metadata = data['metadata']
    route = metadata['on']
    op = metadata.get('op_params', {})
    if not isinstance(op, dict) or route not in ROUTES or 'organization_id' in op:
        raise ValueError('Invalid sandbox input')
    if route == APPLICATION:
        selector = op.get('workload', 'default')
        if selector == 'repository-agent':
            try:
                agent_id = str(UUID(op['agent_id']))
                manifest = metadata['agent_package_digest']
                session = (
                    str(UUID(metadata['ref_id']))
                    if metadata.get('ref_type') == 'agent_turn'
                    else None
                )
                store = op.get('store_response', False)
                if (
                    op.keys()
                    - {
                        'task',
                        'workload',
                        'agent_id',
                        'store_response',
                        'step_tool_ids',
                    }
                    or (session is not None and 'step_tool_ids' in op)
                    or type(store) is not bool
                    or not isinstance(op['task'], str)
                    or not isinstance(manifest, str)
                    or not re.fullmatch('[0-9a-f]{64}', manifest)
                ):
                    raise ValueError
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                raise ValueError('Invalid scheduled repository agent') from error
            fields = [
                1,
                route,
                selector,
                agent_id,
                manifest,
                op['task'],
                store,
                session,
            ]
            if 'step_tool_ids' in op or 'agent_tool_grants' in metadata:
                # Preserve the input digests of previously admitted empty packages.
                fields.extend(
                    [
                        step_ids(op.get('step_tool_ids', [])),
                        metadata.get('agent_tool_grants', []),
                    ]
                )
            return selector, digest(fields)
        contract = contract_for(selector)
        if contract.normalize_task:
            if (
                set(op) - {'model', 'store_response'}
                != {'task', 'workload', *contract.task_fields}
                or metadata.get('ref_type') == 'agent_turn'
            ):
                raise ValueError('Invalid application task')
            if contract.model:
                model_name(op.get('model'))
            return selector, digest([1, route, contract.normalize_task(op)])
        if (
            not isinstance(op.get('task'), str)
            or not isinstance(selector, str)
            or op.keys() - {'task', 'workload', 'store_response', 'model'}
        ):
            raise ValueError('Expected a scheduled application task')
        fields = [selector, op['task'], op.get('store_response', False)]
        if 'model' in op:
            if not contract.model:
                raise ValueError('Workload does not accept a model')
            fields.append(model_name(op['model']))
        if metadata.get('ref_type') == 'agent_turn':
            if not contract.session or op.keys() - {'task', 'model'}:
                raise ValueError('agent turns require the default agent')
            fields.append(str(UUID(metadata['ref_id'])))
    else:
        selector = EXTRACT
        sha = metadata.get('asset_sha256')
        if not isinstance(sha, str) or not re.fullmatch('[a-f0-9]{64}', sha):
            raise ValueError('Sandbox document requires a verified SHA256')
        uri = metadata.get('uri', metadata.get('srcUrl'))
        if (
            not isinstance(uri, str)
            or not re.fullmatch(r's3://[^/?#]+/[^?#]+', uri)
            or metadata.keys() & {'data', 'srcData', 'srcBase64', 'srcFile'}
            or ('uri' in metadata and 'srcUrl' in metadata)
        ):
            raise ValueError('Expected one stable S3 document location')
        fields = [
            selector,
            sha,
            uri,
            op,
            {
                key: metadata.get(key)
                for key in (
                    'ref_id',
                    'ref_type',
                    'pages',
                    'parse_mode',
                    'return_ocr',
                    'args',
                    'run_params',
                    'regions',
                    'mode',
                    'format',
                    'features',
                    'queue_id',
                )
            },
        ]
    return selector, digest([1, route, fields])


def sandbox_pin(input_digest: str, binding_digest: str) -> dict[str, str]:
    """Pin the approved input and deployment outside caller-controlled job data."""
    return {'pin': digest([input_digest, binding_digest])}


class SandboxStore(AttemptStore):
    async def _authority(self, tx: Tx, claim: Claim, *, pending: bool) -> dict | None:
        c = claim.claim_input
        pin = Jsonb(sandbox_pin(c.input_digest, claim.binding_digest))
        data = await tx.fetchval(
            f"""SELECT data FROM {self.schema}.job
                WHERE id=%s AND run_attempt_id=%s AND run_owner=%s AND organization_id=%s
                AND (sandbox=%s OR (%s AND sandbox='{{}}'::jsonb))
                AND state='active' AND run_lease_expires_at>clock_timestamp()
                FOR UPDATE""",
            c.job_id,
            c.run_attempt_id,
            c.run_owner,
            c.organization_id,
            pin,
            pending,
        )
        try:
            if data['metadata']['on'] != c.route or snapshot(data)[1] != c.input_digest:
                return None
        except (ValueError, KeyError, TypeError):
            return None
        granted = await tx.fetchval(
            f"""SELECT true FROM {self.schema}.job_attempt
             WHERE job_id=%s AND run_attempt_id=%s AND run_owner=%s AND executor=%s
             AND terminal_at IS NULL AND recovery_at IS NULL
             AND metadata->'sandbox' @> %s FOR UPDATE""",
            c.job_id,
            c.run_attempt_id,
            c.run_owner,
            c.route.split('://')[0],
            Jsonb(
                {
                    'state': 'pending' if pending else 'claimed',
                    'epoch': c.dispatch_epoch,
                    'worker': str(c.worker_incarnation),
                }
            ),
        )
        return data['metadata'] if granted else None

    async def claim_and_record(
        self, tx: Tx, c: ClaimInput, binding: Binding
    ) -> tuple[Claim, dict]:
        """Record cleanup intent and return the claim and its inserted resource."""
        claim = Claim.bind(c, binding)
        if (
            not c.dispatch_epoch
            or await self._authority(tx, claim, pending=True) is None
        ):
            raise PermissionError('Expired, changed or mistargeted dispatch')
        # The job and attempt are locked. A retry must match the original pin.
        await tx.execute(
            f"UPDATE {self.schema}.job SET sandbox=%s WHERE id=%s AND sandbox='{{}}'::jsonb",
            Jsonb(sandbox_pin(c.input_digest, claim.binding_digest)),
            c.job_id,
        )
        row = await tx.fetchval(
            f"""INSERT INTO {self.schema}.execution_resource AS a
              (run_attempt_id,job_id,claim,binding,deadline,settlement_bound)
              SELECT %s,%s,%s,%s,clock_timestamp()+%s*interval '1 second',
                     clock_timestamp()+%s*interval '1 second'
              FROM {self.schema}.job WHERE id=%s AND run_lease_expires_at>clock_timestamp()
              ON CONFLICT DO NOTHING RETURNING to_jsonb(a)""",
            c.run_attempt_id,
            c.job_id,
            Jsonb(claim.model_dump(mode='json')),
            Jsonb(binding.model_dump(mode='json')),
            binding.timeout_seconds,
            binding.timeout_seconds
            + getattr(
                binding.runtime,
                'max_lifetime_seconds',
                600 if claim.handle.provider == 'gce' else 60,
            ),
            c.job_id,
        )
        if row is None:
            raise PermissionError('Execution closed')
        await tx.execute(
            f"""UPDATE {self.schema}.job_attempt
                SET metadata=jsonb_set(metadata,'{{sandbox,state}}','"claimed"')
                WHERE run_attempt_id=%s""",
            c.run_attempt_id,
        )
        return claim, row

    async def revalidate(
        self, tx: Tx, claim: Claim, *, phase: str | None = None
    ) -> tuple[int, dict] | None:
        """Return the locked resource version and verified job metadata while authorized."""
        c = claim.claim_input
        metadata = await self._authority(tx, claim, pending=False)
        if metadata is None:
            return None
        version = await tx.fetchval(
            f"""SELECT a.version FROM {self.schema}.execution_resource a
            JOIN {self.schema}.job j ON j.id=a.job_id WHERE a.run_attempt_id=%s AND a.job_id=%s
            AND a.claim=%s AND a.phase<>'terminal' AND (%s::text IS NULL OR a.phase=%s)
            AND (a.cleanup='pending' OR (a.phase='running' AND a.plugin_disposition IS NOT NULL))
            AND a.deadline>clock_timestamp() AND j.run_lease_expires_at>clock_timestamp() FOR UPDATE OF a""",
            c.run_attempt_id,
            c.job_id,
            Jsonb(claim.model_dump(mode='json')),
            phase,
            phase,
        )
        return (version, metadata) if version is not None else None

    async def advance(self, tx: Tx, attempt: UUID, version: int, phase: str) -> bool:
        """Advance a single version, allowing failure before readiness."""
        source = {
            'launching': 'intent',
            'ready': 'launching',
            'running': 'ready',
            'terminal': None,
        }[phase]
        return bool(
            await tx.fetchval(
                f"""UPDATE {self.schema}.execution_resource SET phase=%s,version=version+1
            WHERE run_attempt_id=%s AND version=%s AND phase<>'terminal' AND cleanup='pending' AND cleanup_owner IS NULL AND (phase=%s OR %s)
            RETURNING true""",
                phase,
                attempt,
                version,
                source,
                phase == 'terminal',
            )
        )

    async def commit_result(self, tx: Tx, claim: Claim, output: dict) -> bool:
        """Publish the one winner. A repeated acknowledgement is read-only."""
        s = self.schema
        c = claim.claim_input
        if not isinstance(output, dict):
            raise ValueError('Expected a sandbox result object')
        if await tx.fetchval(
            f"""SELECT true FROM {s}.job WHERE id=%s AND sandbox->>'published'=%s
                AND organization_id=%s AND output=%s""",
            c.job_id,
            str(c.run_attempt_id),
            c.organization_id,
            Jsonb(output),
        ):
            return True
        if not await self.revalidate(tx, claim):
            return False
        return bool(
            await tx.fetchval(
                f"""WITH won AS (
                UPDATE {s}.execution_resource SET phase='terminal',version=version+1,
                    next_retry=clock_timestamp()+interval '5 seconds'
                WHERE run_attempt_id=%s AND phase='running' AND deadline>clock_timestamp()
                  AND (plugin_disposition IS NULL OR cleanup='confirmed')
                RETURNING job_id,run_attempt_id)
            UPDATE {s}.job j SET output=%s,
                sandbox=j.sandbox || jsonb_build_object('published',won.run_attempt_id)
            FROM won WHERE j.id=won.job_id AND j.run_attempt_id=won.run_attempt_id
            RETURNING true""",
                c.run_attempt_id,
                Jsonb(output),
            )
        )

    async def reserve_materialization(self, tx: Tx, claim: Claim) -> bool:
        """Reserve the extraction write once, in the transaction that stored its result."""
        c = claim.claim_input
        return bool(
            await tx.fetchval(
                f"""UPDATE {self.schema}.job
               SET sandbox=sandbox || '{{"materialization":"reserved"}}'::jsonb
               WHERE id=%s AND sandbox->>'published'=%s
                 AND organization_id=%s AND NOT sandbox ? 'materialization'
               RETURNING true""",
                c.job_id,
                str(c.run_attempt_id),
                str(c.organization_id),
            )
        )
