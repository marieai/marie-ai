"""Authenticated publish, rule and delivery endpoints on the scheduler database."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from email.message import Message
from typing import Any
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from opentelemetry import metrics, trace
from psycopg_pool import PoolTimeout

from marie.auth.api_key_manager import EVENT_MANAGEMENT_SCOPE, APIKeyManager
from marie.events.access import EventGrant, resolve_event_actor, resolve_event_grant
from marie.events.access_management import register_access_routes
from marie.events.emissions import admit_workflow_event_source
from marie.events.envelope import (
    BATCH_TYPE,
    MAX_EVENT_BYTES,
    MAX_REQUEST_BYTES,
    SINGLE_TYPE,
    InvalidEvent,
    decode_entries,
    valid_uri,
)
from marie.events.json_codec import dumps, loads
from marie.events.pattern import compile_pattern
from marie.events.publish import publish_entries
from marie.events.routing import EventRouter
from marie.events.webhook_sources import (
    authorize_external_sources,
    list_sources,
    load_webhook,
    provision_source,
    set_source_enabled,
)

_PUBLISHED = metrics.get_meter(__name__).create_counter(
    'marie.event_bus.publish.results',
    description='Committed HTTP publish results by status',
)
_TRACER = trace.get_tracer(__name__)


@dataclass(frozen=True)
class _Access:
    router: EventRouter
    owner: tuple[UUID, UUID | None]
    operator: str
    grant: EventGrant | None = None


async def _body(request: Request, limit: int) -> bytes:
    buf = bytearray()
    async for chunk in request.stream():
        if len(chunk) + len(buf) > limit:
            raise HTTPException(413, 'Request exceeds size limit')
        buf.extend(chunk)
    return bytes(buf)


async def _object(request: Request) -> dict[str, Any]:
    try:
        obj = loads(await _body(request, MAX_EVENT_BYTES))
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, 'Invalid JSON') from exc
    if not isinstance(obj, dict):
        raise HTTPException(400, 'Expected a JSON object')
    return obj


async def _save_rule(
    request: Request, access: _Access, rule_id: UUID | None = None
) -> Response:
    body = await _object(request)
    workspace = body.pop('workspace_id', None)
    if workspace is not None:
        if access.grant is None:
            raise ValueError('Workspace is a Studio grouping')
        workspace = str(UUID(str(workspace)))
    return _result(
        await access.router.save_rule(
            *access.owner, body, rule_id, workspace_id=workspace
        )
    )


def _request_id(body: dict[str, Any]) -> str:
    value = body.get('request_id')
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        raise ValueError('A stable request_id (1 to 128 characters) is required')
    return value


def _result(value: Any) -> Response:
    return Response(dumps(value, separators=(',', ':')), media_type='application/json')


def _database_error(exc: Exception) -> HTTPException:
    if getattr(exc, 'sqlstate', None) == 'P0429':
        return HTTPException(
            429, 'Publish quota exceeded', headers={'Retry-After': '1'}
        )
    if getattr(exc, 'sqlstate', None) == '42501':
        return HTTPException(403, 'Inactive event grant or unregistered owner')
    return HTTPException(503, 'Event database unavailable')


def register_event_routes(
    app: FastAPI,
    get_router: Callable[[], EventRouter | None],
    *,
    submit_workflow: Callable[[dict, dict], Awaitable[dict]] | None = None,
) -> None:
    """Register event operations on the default bus."""
    routes = APIRouter(prefix='/api/events', tags=['Event Bus'])
    bearer = HTTPBearer(auto_error=False)

    def authorize(scope: str):
        async def access(
            request: Request,
            credential: HTTPAuthorizationCredentials | None = Depends(bearer),
        ) -> AsyncIterator[_Access]:
            if credential is None:
                raise HTTPException(
                    401,
                    'Bearer credential required',
                    headers={'WWW-Authenticate': 'Bearer'},
                )
            router = get_router()
            if router is None or not router.pool.is_initialized:
                raise HTTPException(503, 'Event bus unavailable')
            try:
                token = credential.credentials
                if request.headers.get('x-marie-studio-user') is not None:
                    if scope in {
                        'events:emit',
                        'events:publish',
                    } or not APIKeyManager.can_delegate_event_management(token):
                        raise HTTPException(403, 'Studio management access denied')
                    try:
                        actor = UUID(request.headers.get('x-marie-studio-user', ''))
                        org = UUID(
                            request.headers.get('x-marie-studio-organization', '')
                        )
                        tenant_header = request.headers.get('x-marie-studio-tenant')
                        tenant = UUID(tenant_header) if tenant_header else None
                    except ValueError as exc:
                        raise HTTPException(403, 'Invalid Studio context') from exc
                    if scope == EVENT_MANAGEMENT_SCOPE and tenant is None:
                        raise HTTPException(
                            400, 'A tenant is required to manage application grants'
                        )
                    if scope != EVENT_MANAGEMENT_SCOPE and tenant is not None:
                        raise HTTPException(
                            400, 'Use organization context for event management'
                        )
                    active = await router.pool.fetchval(
                        """
                        SELECT EXISTS(SELECT FROM marie_studio.organization_membership m
                        JOIN marie_studio."user" u ON u.id=m.user_id
                        WHERE m.organization_id=$1 AND m.user_id=$2 AND m.status='active'
                        AND m.role IN ('owner','admin') AND u.is_active
                        AND ($3::uuid IS NULL OR EXISTS (SELECT FROM marie_runtime.tenant t
                            WHERE t.organization_id=m.organization_id AND t.id=$3 AND t.status='active')))
                        """,
                        org,
                        actor,
                        tenant,
                    )
                    if not active:
                        raise HTTPException(
                            403, 'Active organization administrator required'
                        )
                    yield _Access(router, (org, tenant), f'studio:{actor}')
                else:
                    if scope == EVENT_MANAGEMENT_SCOPE:
                        raise HTTPException(403, 'Studio administrator access required')
                    grant = await resolve_event_grant(router.pool, token)
                    if grant is None:
                        raise HTTPException(
                            401,
                            'Invalid event credential',
                            headers={'WWW-Authenticate': 'Bearer'},
                        )
                    if scope not in grant.scopes:
                        raise HTTPException(403, 'Missing event permission')
                    yield _Access(
                        router,
                        (grant.organization_id, grant.tenant_id),
                        str(grant.principal_id),
                        grant,
                    )
            except LookupError as exc:
                raise HTTPException(404, 'Event bus resource not found') from exc
            except PermissionError as exc:
                raise HTTPException(403, 'Event bus access denied') from exc
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            except (psycopg.Error, PoolTimeout) as exc:
                raise _database_error(exc) from exc

        return Depends(access)

    publish_access = authorize('events:publish')
    read_access = authorize('events:read')
    rule_access = authorize('events:rules:write')
    recovery_access = authorize('events:deliveries:write')

    @routes.post('/put')
    async def put(request: Request, access: _Access = publish_access) -> Any:
        header = Message()
        header['content-type'] = request.headers.get('content-type', '')
        media = header.get_content_type()
        if (
            media not in (SINGLE_TYPE, BATCH_TYPE)
            or header.get_content_charset('utf-8') != 'utf-8'
        ):
            raise HTTPException(
                415, 'Expected structured CloudEvents JSON or a JSON batch'
            )
        batch = media == BATCH_TYPE
        entries = decode_entries(
            await _body(request, MAX_REQUEST_BYTES if batch else MAX_EVENT_BYTES),
            batch=batch,
        )
        sources = {
            entry.envelope['source']
            for entry in entries
            if isinstance(entry.envelope.get('source'), str)
            and valid_uri(entry.envelope['source'])
        }
        if not batch and entries[0].error:
            raise InvalidEvent(entries[0].error)
        with _TRACER.start_as_current_span('marie.event_bus.publish') as span:
            async with access.router.pool.acquire() as conn, conn.transaction():
                assert access.grant is not None
                grant = await resolve_event_actor(
                    conn, access.grant.credential_id, 'events:publish'
                )
                if (
                    grant is None
                    or grant.principal_id != access.grant.principal_id
                    or not all(grant.allows(source) for source in sources)
                ):
                    raise HTTPException(
                        403, 'Source is outside the active publish grant'
                    )
                await authorize_external_sources(conn, *access.owner, sorted(sources))
                results = await publish_entries(
                    conn, *access.owner, entries, workspace_id=grant.workspace_id
                )
            span.set_attribute('messaging.batch.message_count', len(entries))
            for result in results:
                _PUBLISHED.add(1, {'status': result['status']})
        if batch:
            return {'results': results}
        result = results[0]
        return JSONResponse(
            result, status_code=409 if result['status'] == 'conflict' else 200
        )

    @routes.post('/webhooks/{registration_id}')
    async def receive_webhook(registration_id: UUID, request: Request) -> Response:
        router = get_router()
        if router is None or not router.pool.is_initialized:
            raise HTTPException(503, 'Event bus unavailable')
        raw = await _body(request, MAX_EVENT_BYTES)
        try:
            async with router.pool.acquire() as conn, conn.transaction():
                binding = await load_webhook(conn, registration_id)
                if binding is None:
                    raise HTTPException(404, 'Unknown webhook source')
                if not binding.authenticated(
                    raw, request.headers.get(binding.signature_header, '')
                ):
                    raise HTTPException(401, 'Invalid webhook signature')
                entry = binding.normalize(raw)
                [result] = await publish_entries(
                    conn,
                    binding.organization_id,
                    binding.tenant_id,
                    [entry],
                    workspace_id=binding.workspace_id,
                )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except (psycopg.Error, PoolTimeout) as error:
            raise _database_error(error) from error
        return JSONResponse(
            result, status_code=409 if result['status'] == 'conflict' else 200
        )

    @routes.post('/workflows/{registration_id}/submit')
    async def submit(
        registration_id: UUID,
        request: Request,
        access: _Access = authorize('events:emit'),
    ) -> Response:
        body = await _object(request)
        if (
            set(body) - {'ref_type', 'ref_id', 'run_config'}
            or not all(
                isinstance(body.get(k), str) and 0 < len(body[k]) <= 256
                for k in ('ref_type', 'ref_id')
            )
            or not isinstance(body.get('run_config', {}), dict)
        ):
            raise ValueError('Expected ref_type, ref_id and optional object run_config')
        if submit_workflow is None:
            raise HTTPException(503, 'Workflow admission unavailable')
        assert access.grant is not None
        async with access.router.pool.acquire() as conn, conn.transaction():
            grant = await resolve_event_actor(
                conn, access.grant.credential_id, 'events:emit'
            )
            if grant is None or grant.principal_id != access.grant.principal_id:
                raise PermissionError('Workflow credential revoked')
            registration = await admit_workflow_event_source(
                conn, registration_id, grant
            )
        return _result(await submit_workflow(registration, body))

    @routes.get('/targets')
    async def targets(
        workspace_id: UUID | None = None,
        include_disabled: bool = False,
        access: _Access = read_access,
    ) -> Response:
        org, tenant = access.owner
        return _result(
            await access.router.dispatch.list_targets(
                organization_id=org,
                tenant_id=tenant,
                workspace_id=workspace_id,
                include_disabled=include_disabled,
            )
        )

    @routes.put('/targets/{alias}')
    async def save_target(
        alias: str,
        request: Request,
        access: _Access = authorize('events:targets:write'),
    ) -> Response:
        org, tenant = access.owner
        body = await _object(request)
        workspace = body.pop('workspace_id', None)
        if workspace is not None and access.grant is None:
            raise ValueError('Workspace is a Studio grouping')
        secret = body.pop('signing_secret', None)
        return _result(
            await access.router.dispatch.provision(
                alias,
                body,
                organization_id=org,
                tenant_id=tenant,
                workspace_id=workspace,
                signing_secret=secret,
                self_service=True,
            )
        )

    @routes.post('/targets/{alias}/enabled')
    async def enable_target(
        alias: str,
        request: Request,
        access: _Access = authorize('events:targets:write'),
    ) -> Response:
        body = await _object(request)
        if (
            set(body) - {'workspace_id', 'enabled'}
            or type(body.get('enabled')) is not bool
        ):
            raise ValueError('Expected enabled and optional workspace_id')
        if body.get('workspace_id') is not None and access.grant is None:
            raise ValueError('Workspace is a Studio grouping')
        org, tenant = access.owner
        return _result(
            await access.router.dispatch.set_enabled(
                alias,
                body['enabled'],
                organization_id=org,
                tenant_id=tenant,
                workspace_id=body.get('workspace_id'),
                self_service=True,
            )
        )

    @routes.get('/sources')
    async def sources(access: _Access = read_access) -> Response:
        org, tenant = access.owner
        async with access.router.pool.acquire() as conn:
            return _result(
                await list_sources(conn, organization_id=org, tenant_id=tenant)
            )

    @routes.put('/sources/webhook/{alias}')
    async def save_source(
        alias: str,
        request: Request,
        access: _Access = authorize('events:sources:write'),
    ) -> Response:
        org, tenant = access.owner
        body = await _object(request)
        workspace = body.pop('workspace_id', None)
        if workspace is not None and access.grant is None:
            raise ValueError('Workspace is a Studio grouping')
        secret = body.pop('signing_secret', None)
        async with access.router.pool.acquire() as conn, conn.transaction():
            registration_id = await provision_source(
                conn,
                alias,
                'webhook',
                body,
                organization_id=org,
                tenant_id=tenant,
                workspace_id=workspace,
                signing_secret=secret,
                self_service=True,
            )
        return _result(
            {
                'id': str(registration_id),
                'path': f'/api/events/webhooks/{registration_id}',
            }
        )

    @routes.post('/sources/{registration_id}/enabled')
    async def enable_source(
        registration_id: UUID,
        request: Request,
        access: _Access = authorize('events:sources:write'),
    ) -> Response:
        body = await _object(request)
        if set(body) != {'enabled'} or type(body['enabled']) is not bool:
            raise ValueError('Expected enabled')
        async with access.router.pool.acquire() as conn, conn.transaction():
            found = await set_source_enabled(
                conn,
                registration_id,
                body['enabled'],
                organization_id=access.owner[0],
                tenant_id=access.owner[1],
                self_service=True,
            )
        if not found:
            raise LookupError('Unknown source')
        return _result({'id': str(registration_id), 'enabled': body['enabled']})

    @routes.post('/test-pattern')
    async def test_pattern(request: Request, access: _Access = read_access) -> Any:
        body = await _object(request)
        if not isinstance(body.get('event'), dict):
            raise InvalidEvent('Expected an event object')
        matcher = compile_pattern(body.get('pattern'))
        mismatch = matcher.first_mismatch(body['event'])
        return {'matched': mismatch is None, 'first_mismatch': mismatch}

    @routes.get('/events/{event_id}')
    async def event(event_id: UUID, access: _Access = read_access) -> Any:
        # Return the stored JSON text to retain exact decimal values from the producer.
        raw = await access.router.pool.fetchval(
            '''SELECT row_to_json(e)::text FROM marie_scheduler.event_bus_receipt r
               CROSS JOIN LATERAL marie_scheduler.event_bus_lookup(r.organization_id,r.tenant_id,r.event_id) e
               WHERE r.organization_id=$1 AND ($2::uuid IS NULL OR r.tenant_id=$2) AND r.event_id=$3''',
            *access.owner,
            event_id,
        )
        if raw is None:
            raise LookupError
        record = loads(raw)
        record['deliveries'] = await access.router.deliveries(
            *access.owner, event_id=event_id
        )
        return _result(record)

    @routes.post('/rules')
    async def create(request: Request, access: _Access = rule_access) -> Any:
        return await _save_rule(request, access)

    @routes.get('/rules')
    async def rules(access: _Access = read_access) -> Any:
        return _result(await access.router.list_rules(*access.owner))

    @routes.get('/rules/{rule_id}')
    async def rule(rule_id: UUID, access: _Access = read_access) -> Any:
        return _result(await access.router.get_rule(*access.owner, rule_id))

    @routes.put('/rules/{rule_id}')
    async def update(
        rule_id: UUID, request: Request, access: _Access = rule_access
    ) -> Any:
        return await _save_rule(request, access, rule_id)

    @routes.delete('/rules/{rule_id}')
    async def delete(rule_id: UUID, access: _Access = rule_access) -> Any:
        return _result(await access.router.delete_rule(*access.owner, rule_id))

    @routes.post('/rules/{rule_id}/enable')
    async def enable(rule_id: UUID, access: _Access = rule_access) -> Any:
        return _result(
            await access.router.set_rule_enabled(*access.owner, rule_id, True)
        )

    @routes.post('/rules/{rule_id}/disable')
    async def disable(rule_id: UUID, access: _Access = rule_access) -> Any:
        return _result(
            await access.router.set_rule_enabled(*access.owner, rule_id, False)
        )

    @routes.get('/rules/{rule_id}/deliveries')
    async def deliveries(
        rule_id: UUID, limit: int = 100, access: _Access = read_access
    ) -> Any:
        return _result(
            await access.router.deliveries(*access.owner, rule_id, limit=limit)
        )

    @routes.get('/deliveries/{delivery_id}')
    async def delivery(delivery_id: UUID, access: _Access = read_access) -> Any:
        return _result(await access.router.delivery_detail(*access.owner, delivery_id))

    @routes.get('/dead-letters')
    async def dead_letters(
        rule_id: UUID | None = None, limit: int = 100, access: _Access = read_access
    ) -> Any:
        return _result(
            await access.router.deliveries(
                *access.owner, rule_id, dead_only=True, limit=limit
            )
        )

    @routes.post('/dead-letters/redrive')
    async def redrive(request: Request, access: _Access = recovery_access) -> Any:
        body = await _object(request)
        return _result(
            await access.router.redrive(
                *access.owner,
                body.get('delivery_id'),
                operator=access.operator,
                request_id=_request_id(body),
            )
        )

    @routes.post('/dead-letters/skip')
    async def skip(request: Request, access: _Access = recovery_access) -> Any:
        body = await _object(request)
        return _result(
            await access.router.skip(
                *access.owner,
                body.get('delivery_id'),
                operator=access.operator,
                request_id=_request_id(body),
            )
        )

    @routes.post('/rules/{rule_id}/replay')
    async def replay(
        rule_id: UUID, request: Request, access: _Access = recovery_access
    ) -> Any:
        return _result(
            await access.router.replay(*access.owner, rule_id, await _object(request))
        )

    @routes.get('/replays/{replay_id}')
    async def replay_status(replay_id: UUID, access: _Access = read_access) -> Any:
        return _result(await access.router.get_replay(*access.owner, replay_id))

    register_access_routes(routes, authorize(EVENT_MANAGEMENT_SCOPE))
    app.include_router(routes)
