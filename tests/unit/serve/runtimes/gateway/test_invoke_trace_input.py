import asyncio
import json
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from openinference.semconv.trace import SpanAttributes
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import marie.helper
from marie.serve.runtimes.gateway.marie.llm_dispatch_runtime import (  # noqa: F401
    GatewayLlmDispatchRuntime,
)
from marie.serve.runtimes.gateway.request_handling import GatewayRequestHandler
from marie.serve.runtimes.servers import marie_gateway as gateway_module


@pytest_asyncio.fixture
async def invoke_app(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[
    tuple[FastAPI, gateway_module.MarieServerGateway, InMemorySpanExporter]
]:
    def init_server(self, **_kwargs) -> None:
        self.logger = MagicMock()
        self.meter = None
        self.runtime_args = SimpleNamespace()

    monkeypatch.setattr(gateway_module.CompositeServer, '__init__', init_server)
    monkeypatch.setattr(gateway_module, 'get_or_reuse_loop', asyncio.get_running_loop)
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    monkeypatch.setattr(gateway_module, 'install', MagicMock())
    monkeypatch.setattr(gateway_module, 'load_env_file', MagicMock())
    monkeypatch.setattr(gateway_module.ModelRegistry, 'configure', MagicMock())
    for name in (
        'PostgreSQLKV',
        'get_etcd_client',
        'convert_to_etcd_args',
        'DesiredStore',
        'StatusStore',
        'SemaphoreStore',
        'SlotCapacityManager',
        'JobManager',
        'PostgreSQLJobScheduler',
        'register_wasm_routes',
        'register_blueprint_routes',
        'register_kb_routes',
    ):
        monkeypatch.setattr(gateway_module, name, MagicMock())
    for name in ('stream', 'Call', 'dry_run'):
        monkeypatch.setattr(
            GatewayRequestHandler, name, getattr(GatewayRequestHandler, name)
        )
    monkeypatch.setattr(
        marie.helper, 'extend_rest_interface', marie.helper.extend_rest_interface
    )
    registered_key = gateway_module.APIKeyManager.is_valid
    monkeypatch.setattr(gateway_module.APIKeyManager, '_keys', {})
    monkeypatch.setattr(
        gateway_module.APIKeyManager, 'is_valid', lambda token: token == 'test-auth' or registered_key(token)
    )
    config = dict.fromkeys(
        ('provider', 'hostname', 'port', 'username', 'password', 'database'), 'test'
    )
    gateway = gateway_module.MarieServerGateway(
        kv_store_kwargs=config, job_scheduler_kwargs=config
    )
    gateway.decode_request = AsyncMock(
        return_value=SimpleNamespace(parameters={'status': 'ok', 'job_id': 'job-1'})
    )
    app = marie.helper.extend_rest_interface(FastAPI())
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    yield app, gateway, exporter
    FastAPIInstrumentor.uninstrument_app(app)
    provider.shutdown()


@pytest.mark.asyncio
async def test_invoke_records_original_json_on_http_root(invoke_app) -> None:
    app, gateway, exporter = invoke_app
    payload = {
        'header': {'request_id': 'request-1'},
        'parameters': {
            'command': 'submit',
            'metadata': {'ref_id': 'document-1', 'pages': [1, 2]},
            'prompt': 'Full submitted content ' * 300,
        },
        'data': None,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/v1/invoke',
            json=payload,
            headers={'Authorization': 'Bearer test-auth'},
        )

    assert response.status_code == 200
    spans = exporter.get_finished_spans()
    root = next(span for span in spans if span.parent is None)
    assert root.name == 'POST /api/v1/invoke'
    assert json.loads(root.attributes[SpanAttributes.INPUT_VALUE]) == payload
    assert root.attributes[SpanAttributes.INPUT_MIME_TYPE] == 'application/json'
    assert (
        gateway.decode_request.await_args.args[0].parameters['api_key'] == 'test-auth'
    )
    assert all(
        SpanAttributes.INPUT_VALUE not in span.attributes
        for span in spans
        if span is not root
    )


@pytest.mark.asyncio
async def test_invoke_redacts_submitted_credentials_without_mutating_request(
    invoke_app,
) -> None:
    app, gateway, exporter = invoke_app
    payload = {
        'header': {'Authorization': 'secret-header', 'request_id': 'request-1'},
        'parameters': {
            'api_key': 'caller-key',
            'metadata': {'Password': 'secret-password', 'ref_id': 'document-1'},
            'image': 'data:image/png;base64,secret-image',
        },
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/v1/invoke',
            json=payload,
            headers={'Authorization': 'Bearer test-auth'},
        )

    assert response.status_code == 200
    root = next(span for span in exporter.get_finished_spans() if span.parent is None)
    assert json.loads(root.attributes[SpanAttributes.INPUT_VALUE]) == {
        'header': {'request_id': 'request-1'},
        'parameters': {
            'metadata': {'ref_id': 'document-1'},
            'image': 'marie://unresolved-media',
        },
    }
    assert gateway.decode_request.await_args.args[0].parameters == payload['parameters']


@pytest.mark.asyncio
async def test_http_job_uses_authenticated_bearer_for_admission(invoke_app) -> None:
    app, gateway, _ = invoke_app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/v1/invoke',
            json={
                'parameters': {
                    'invoke_action': {
                        'command': 'job',
                        'action': 'submit',
                        'api_key': 'caller-key',
                    }
                }
            },
            headers={'Authorization': 'Bearer test-auth'},
        )
    assert response.status_code == 200
    action = gateway.decode_request.await_args.args[0].parameters['invoke_action']
    assert action['api_key'] == 'test-auth'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('body', 'token', 'status'),
    [(b'not-json', 'test-auth', 400), (b'{"parameters": {}}', 'invalid', 401)],
)
async def test_rejected_invoke_does_not_record_input(
    invoke_app, body, token, status
) -> None:
    app, gateway, exporter = invoke_app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/v1/invoke',
            content=body,
            headers={
                'Authorization': f'Bearer {token}',
                'Content-Type': 'application/json',
            },
        )

    assert response.status_code == status
    gateway.decode_request.assert_not_awaited()
    assert all(
        SpanAttributes.INPUT_VALUE not in span.attributes
        for span in exporter.get_finished_spans()
    )


@pytest.mark.asyncio
async def test_workspace_bearers_submit_existing_planner_to_postgres(
    invoke_app, monkeypatch
):
    """Run the HTTP route, live grants, planner and normal scheduler persistence together."""
    from hashlib import sha256
    from uuid import uuid4

    from marie.auth.api_key_manager import KeyGenerator
    from marie.query_planner.base import QueryPlanRegistry
    from marie.scheduler.services.dag_submission_service import DagSubmissionService
    from tests.integration.scheduler._queue_consumer_harness import owned_database

    app, gateway, exporter = invoke_app
    gateway.event_router = None
    gateway.llm_dispatch_runtime = SimpleNamespace(
        config=SimpleNamespace(fabric_group_id='default')
    )
    gateway.gateway_instance_id = 'test'
    for field in ('_metadata', '_plans', '_id_to_name'):
        monkeypatch.setattr(QueryPlanRegistry, field, {})
    monkeypatch.setattr(QueryPlanRegistry, '_storage_path', None)
    name = 'workspace-example'
    assert QueryPlanRegistry.register_from_json(
        name,
        {
            'nodes': [
                {
                    'task_id': 'root',
                    'query_str': 'example',
                    'dependencies': [],
                    'definition': {'method': 'NOOP'},
                }
            ]
        },
    )
    async with (
        owned_database() as (repo, conn, config),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='http://test'
        ) as client,
    ):
        monkeypatch.setattr(gateway_module.APIKeyManager, '_database', repo)
        service = DagSubmissionService(
            repository=repo,
            dag_admission_callback=AsyncMock(),
            known_queues=set(),
            notify_callback=AsyncMock(),
            is_running=lambda: True,
            submission_processed_callback=None,
            logger=MagicMock(),
        )
        gateway.job_scheduler = SimpleNamespace(
            repository=repo, submit_job=service.submit
        )
        org, user, east, west = [uuid4() for _ in range(4)]
        await conn.execute(
            """INSERT INTO marie_runtime."user"(id,email)
                            VALUES (%s,'actor@example.test')""",
            user,
        )
        await conn.execute(
            """INSERT INTO marie_runtime.organization(id,name,slug,owner_id)
                            VALUES (%s,'Example','example',%s)""",
            org,
            user,
        )
        await conn.execute(
            """INSERT INTO marie_runtime.organization_membership(organization_id,user_id)
                            VALUES (%s,%s)""",
            org,
            user,
        )
        personal = KeyGenerator.generate_key('mau_')
        studio = KeyGenerator.generate_key('mas_')
        for workspace, token in [(east, personal), (west, studio)]:
            await conn.execute(
                "INSERT INTO marie_runtime.workspace_identity VALUES (%s,%s,'active')",
                workspace,
                org,
            )
            await conn.execute(
                "INSERT INTO marie_runtime.workspace_membership VALUES (%s,%s,%s,'admin','active')",
                org,
                workspace,
                user,
            )
            if workspace == west:
                await conn.execute(
                    """INSERT INTO marie_runtime.workspace_service_principal
                    (id,organization_id,workspace_id,name,grants)
                    VALUES (%s,%s,%s,'Studio',ARRAY['studio:submit'])""",
                    west,
                    org,
                    west,
                )
            await conn.execute(
                """INSERT INTO marie_runtime.api_key
                (organization_id,workspace_id,issued_by,user_id,service_principal_id,key_type,key_hash,key_prefix,roles)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                org,
                workspace,
                user,
                user if workspace == east else None,
                west if workspace == west else None,
                token[:3],
                sha256(token.encode()).hexdigest(),
                token[:10],
                ['studio:submit'] if workspace == west else [],
            )
        await conn.execute(
            """INSERT INTO marie_runtime.query_plan_routes
             VALUES (%s,%s,%s,%s,ARRAY['default'])""",
            uuid4(),
            east,
            org,
            name,
        )

        async def submit(token: str, command: str = 'job', **metadata):
            action = {
                'command': command,
                'action': 'submit',
                'action_type': 'command',
                'name': name,
                'metadata': {
                    'project_id': 'p',
                    'ref_id': 'same',
                    'ref_type': 'invoice',
                    'planner': name,
                    **metadata,
                },
            }
            return await client.post(
                '/api/v1/invoke',
                json={'parameters': {'invoke_action': action}},
                headers={'Authorization': 'Bearer ' + token},
            )

        import psycopg

        from marie.auth.api_key_manager import APIKeyManager
        from marie.auth.provision import enroll

        operator = KeyGenerator.generate_key('mas_')
        with psycopg.connect(
            host="127.0.0.1",
            port=config["port"],
            user="postgres",
            dbname=config["database"],
        ) as admin:
            enroll(
                admin,
                'operator',
                operator,
                ['gateway:service', 'runtime-observability'],
                ['default'],
            )
            with pytest.raises(ValueError, match="already registered"):
                enroll(admin, 'duplicate', operator, ['gateway:service'], [])
        assert (await submit(operator)).status_code == 403
        assert APIKeyManager.can_observe_runtime(operator, 'default')
        assert not APIKeyManager.can_observe_runtime(operator, 'other')
        assert not APIKeyManager.can_admin_runtime_routing(operator, 'default')
        assert (await submit(personal, command='nodes')).status_code == 403
        assert (await submit(personal, workspace_id=str(west))).status_code == 403
        assert (await submit(personal, organization_id=str(uuid4()))).status_code == 403
        assert (await submit(personal, user_id=str(uuid4()))).status_code == 403
        assert (await submit(studio, user_id=str(user))).status_code == 403
        assert (await submit(studio)).status_code == 403
        accepted = await submit(personal)
        assert accepted.json()['parameters'].get('status') == 'ok', accepted.text
        await conn.execute(
            "UPDATE marie_runtime.query_plan_routes SET workspace_id=%s", west
        )
        assert (await submit(personal)).status_code == 403
        assert (await submit(studio, user_id=str(uuid4()))).status_code == 403
        second = await submit(studio, user_id=str(user))
        assert second.json()['parameters'].get('status') == 'ok', second.text
        for result, workspace, token in [
            (accepted, east, personal),
            (second, west, studio),
        ]:
            job = await repo.get_job_by_id(result.json()['parameters']['job_id'])
            assert job._organization_id == org
            assert job.data['metadata']['workspace_id'] == str(workspace)
            assert job.data['metadata']['user_id'] == str(user)
            assert job.data['metadata']['api_key_id']
            assert token not in str(job.data)
            assert token not in str(exporter.get_finished_spans())
            assert (
                await repo.get_job_by_policy('invoice', 'same', str(workspace))
            ).id == job.id
        await conn.execute(
            "UPDATE marie_runtime.workspace_membership SET status='suspended'"
        )
        assert (await submit(personal)).status_code == 401
        assert (await submit(studio, user_id=str(user))).status_code == 403
        integration = KeyGenerator.generate_key('mas_')
        principal = uuid4()
        await conn.execute(
            "UPDATE marie_runtime.workspace_membership SET status='active'"
        )
        await conn.execute(
            """INSERT INTO marie_runtime.workspace_service_principal
                (id,organization_id,workspace_id,name,grants)
                VALUES (%s,%s,%s,'gen5',ARRAY['jobs:submit'])""",
            principal,
            org,
            west,
        )
        await conn.execute(
            """INSERT INTO marie_runtime.api_key
            (organization_id,workspace_id,issued_by,service_principal_id,key_type,key_hash,key_prefix,roles)
            VALUES (%s,%s,%s,%s,'mas',%s,%s,ARRAY['jobs:submit'])""",
            org,
            west,
            user,
            principal,
            sha256(integration.encode()).hexdigest(),
            integration[:10],
        )
        await conn.execute(
            "UPDATE marie_runtime.workspace_membership SET status='suspended'"
        )
        assert (await submit(integration, user_id=str(user))).status_code == 403
        assert (
            await submit(integration, on='agent_executor://agent/execute')
        ).status_code == 403
        third = await submit(integration, ref_id='external')
        job = await repo.get_job_by_id(third.json()['parameters']['job_id'])
        assert job.data['metadata']['service_principal_id'] == str(principal)
        assert job.data['metadata']['workspace_id'] == str(west)
        assert 'user_id' not in job.data['metadata']
        await conn.execute(
            "UPDATE marie_runtime.workspace_service_principal SET grants='{}' WHERE id=%s",
            principal,
        )
        assert (await submit(integration)).status_code == 401
        await conn.execute("UPDATE marie_runtime.api_key SET enabled=false")
        assert (await submit(studio, user_id=str(user))).status_code == 401
        assert (await submit(personal)).status_code == 401
        assert (await submit(operator)).status_code == 401
        assert not APIKeyManager.can_observe_runtime(operator, 'default')
        assert await conn.fetchval('SELECT count(*) FROM marie_scheduler.job') == 3
