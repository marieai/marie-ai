from importlib import import_module
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.scheduler.llm_routing import TrustedRoutingOverride
from marie.serve.runtimes.gateway.marie.llm_dispatch_runtime import (  # noqa: F401
    GatewayLlmDispatchRuntime,
)
from marie.serve.runtimes.servers.marie_gateway import MarieServerGateway

gateway_module = import_module(MarieServerGateway.__module__)
DEFAULT_ORGANIZATION = UUID('00000000-0000-4000-8000-000000000011')
SUBMISSION_KEY = KeyGenerator.generate_key('mas_')


@pytest.fixture(autouse=True)
def register_submission_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    APIKeyManager.add_key({'name': 'test gateway', 'api_key': SUBMISSION_KEY})


def build_gateway() -> tuple[MarieServerGateway, list[Any]]:
    gateway = object.__new__(MarieServerGateway)
    submitted: list[Any] = []

    async def submit(work_info: Any) -> str:
        submitted.append(work_info)
        return work_info.id

    gateway.job_scheduler = SimpleNamespace(
        submit_job=submit,
        repository=SimpleNamespace(
            get_default_job_organization=AsyncMock(return_value=DEFAULT_ORGANIZATION)
        ),
    )
    gateway.llm_dispatch_runtime = SimpleNamespace(
        config=SimpleNamespace(fabric_group_id='default')
    )
    gateway.event_router = object()
    gateway.gateway_instance_id = 'gateway-1'
    gateway.logger = MagicMock()
    return gateway, submitted


def submission_message() -> dict[str, object]:
    return {
        'api_key': SUBMISSION_KEY,
        'action_type': 'invoke',
        'command': 'submit',
        'action': 'submit',
        'name': 'extract',
        'metadata': {
            'project_id': 'project-1',
            'ref_type': 'invoice',
            'ref_id': 'document-1',
            'planner': 'extract',
        },
    }


@pytest.mark.asyncio
async def test_submission_persists_http_context_instead_of_caller_context() -> None:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider

    gateway, submitted = build_gateway()
    provider = TracerProvider()
    message = submission_message()
    message['submission_trace_context'] = {'traceparent': 'caller-controlled'}
    with provider.get_tracer('test').start_as_current_span(
        'POST /api/v1/invoke'
    ) as span:
        response = await gateway.handle_job_submit_command(message)
        context = span.get_span_context()
        assert span.attributes['marie.submission_id'] == response.parameters['job_id']
        assert span.attributes['session.id'] == response.parameters['job_id']
    carrier = submitted[0].data['submission_trace_context']
    assert carrier['traceparent'] == (
        f'00-{context.trace_id:032x}-{context.span_id:016x}-{int(context.trace_flags):02x}'
    )
    assert message['submission_trace_context'] == {'traceparent': 'caller-controlled'}
    provider.shutdown()


@pytest.mark.asyncio
async def test_submission_uses_admitted_thread_for_session_only() -> None:
    from opentelemetry.sdk.trace import TracerProvider

    gateway, _ = build_gateway()
    thread = UUID('3134bdb9-5477-40d9-990c-c5a19b26426d')

    async def admit(work: Any) -> str:
        work._agent_thread_id = thread
        return work.id

    gateway.job_scheduler.submit_job = admit
    provider = TracerProvider()
    with provider.get_tracer('test').start_as_current_span('POST /api/v1/invoke') as span:
        response = await gateway.handle_job_submit_command(submission_message())
        assert span.attributes['session.id'] == str(thread)
        assert span.attributes['marie.submission_id'] == response.parameters['job_id']
    provider.shutdown()


@pytest.mark.asyncio
async def test_submission_without_active_trace_discards_caller_context() -> None:
    from opentelemetry import context as context_api
    from opentelemetry.context import Context

    gateway, submitted = build_gateway()
    message = submission_message()
    message['submission_trace_context'] = {'traceparent': 'caller-controlled'}
    token = context_api.attach(Context())
    try:
        await gateway.handle_job_submit_command(message)
    finally:
        context_api.detach(token)
    assert submitted[0].data['submission_trace_context'] == {}


@pytest.mark.asyncio
async def test_gateway_marks_operator_override_as_trusted_scheduler_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, submitted = build_gateway()
    monkeypatch.delenv('MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT', raising=False)
    override = TrustedRoutingOverride(
        pool_id='document-small',
        actor='routing-admin',
        reason='qualification replay',
    )

    response = await gateway.handle_job_submit_command(
        submission_message(), routing_override=override
    )

    assert response.parameters['status'] == 'ok'
    assert submitted[0].routing_request_source == 'operator'
    assert submitted[0].routing_override == override
    assert submitted[0].data['metadata'].get('pool_id') is None


@pytest.mark.asyncio
async def test_gateway_generates_job_id_without_publishing_acceptance_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, submitted = build_gateway()
    monkeypatch.delenv('MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT', raising=False)

    response = await gateway.handle_job_submit_command(submission_message())

    assert len(submitted) == 1
    job_id = submitted[0].id
    assert UUID(job_id).version == 7
    assert response.parameters['job_id'] == job_id
    assert submitted[0]._publish_accepted_event is False
    assert submitted[0]._job_event_scope == gateway_module.JobEventScope(DEFAULT_ORGANIZATION)
    assert submitted[0]._organization_id == DEFAULT_ORGANIZATION
    assert submitted[0].data['metadata']['organization_id'] == str(DEFAULT_ORGANIZATION)
    assert 'event_notifications' not in response.parameters
    assert 'api_key' not in submitted[0].data


@pytest.mark.asyncio
async def test_unregistered_personal_key_cannot_use_single_org_fallback() -> None:
    gateway, submitted = build_gateway()
    message = submission_message()
    message['api_key'] = KeyGenerator.generate_key('mau_')
    message['metadata']['organization_id'] = str(DEFAULT_ORGANIZATION)
    await gateway.handle_job_submit_command(message)
    assert not submitted
    gateway.job_scheduler.repository.get_default_job_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_gateway_can_publish_optional_accepted_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, submitted = build_gateway()
    from uuid import uuid4

    from marie.auth.api_key_manager import APIKeyManager, KeyGenerator

    token = KeyGenerator.generate_key('mas_')
    org = uuid4()
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    APIKeyManager.add_key(dict(name='submit', api_key=token, organization_id=org))
    monkeypatch.setenv('MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT', 'true')
    message = submission_message()
    message['metadata'].update(organization_id=str(uuid4()), tenant_id=str(uuid4()))
    message['api_key'] = token
    await gateway.handle_job_submit_command(message)
    assert not submitted
    message['metadata']['organization_id'] = str(org)
    message['api_key'] = token
    response = await gateway.handle_job_submit_command(message)
    assert response.parameters['job_id'] == submitted[0].id
    assert submitted[0]._publish_accepted_event is True
    assert submitted[0]._job_event_scope == gateway_module.JobEventScope(org)
    assert submitted[0]._organization_id == org
    gateway.job_scheduler.repository.get_default_job_organization.assert_not_awaited()
    assert submitted[0].data['metadata']['organization_id'] == str(org)
    assert 'tenant_id' not in submitted[0].data['metadata']
    assert token not in str(submitted[0].data)


@pytest.mark.asyncio
async def test_disabled_event_bus_keeps_scoped_work_executable(monkeypatch):
    from uuid import uuid4

    gateway, submitted = build_gateway()
    gateway.event_router = None
    scope = gateway_module.JobEventScope(uuid4())
    monkeypatch.setattr(
        gateway_module.APIKeyManager, 'job_event_scope', lambda _: scope
    )
    response = await gateway.handle_job_submit_command(submission_message())
    assert response.parameters['status'] == 'ok'
    assert (
        response.parameters['event_notifications'] == gateway_module.DISABLED_JOB_EVENTS
    )
    assert submitted[0]._job_event_scope is None
    assert submitted[0]._organization_id == scope.organization_id
    assert '_organization_id' not in submitted[0].model_dump()


@pytest.mark.asyncio
async def test_organization_only_admission(monkeypatch):
    from uuid import uuid4

    gateway, submitted = build_gateway()
    scope = gateway_module.JobEventScope(uuid4())
    monkeypatch.setattr(gateway_module.APIKeyManager, 'job_event_scope', lambda _: scope)
    await gateway.handle_job_submit_command(submission_message())
    assert submitted[0]._organization_id == scope.organization_id
    monkeypatch.setattr(gateway_module.APIKeyManager, 'job_event_scope', lambda _: None)
    message = submission_message()
    message['metadata']['organization_id'] = str(scope.organization_id)
    message['_organization_id'] = str(scope.organization_id)
    response = await gateway.handle_job_submit_command(message)
    assert response.parameters['status'] == 'error'
    assert len(submitted) == 1


async def test_gateway_rejects_missing_default_and_restricted_keys() -> None:
    gateway, submitted = build_gateway()
    lookup = gateway.job_scheduler.repository.get_default_job_organization
    lookup.side_effect = ValueError('Job submission requires exactly one default organization')
    reply = await gateway.handle_job_submit_command(submission_message())
    assert 'exactly one default organization' in reply.parameters['msg']
    restricted = KeyGenerator.generate_key('mas_')
    APIKeyManager.add_key({'name': 'restricted', 'api_key': restricted, 'tenant_id': 'tenant-a'})
    for credential in (restricted, None):
        reply = await gateway.handle_job_submit_command(dict(submission_message(), api_key=credential))
        assert reply.parameters['status'] == 'error'
    lookup.assert_awaited_once()
    assert not submitted


@pytest.mark.asyncio
async def test_gateway_does_not_duplicate_delegated_submission_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, _ = build_gateway()
    gateway.job_scheduler.submit_job = AsyncMock(
        side_effect=RuntimeError('database unavailable')
    )
    failed = AsyncMock(return_value=True)
    monkeypatch.setattr(gateway_module, 'publish_job_event', failed)

    response = await gateway.handle_job_submit_command(submission_message())

    assert response.parameters['status'] == 'error'
    failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_gateway_rejects_invalid_accepted_event_flag_before_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, submitted = build_gateway()
    monkeypatch.setenv('MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT', 'invalid')

    response = await gateway.handle_job_submit_command(submission_message())

    assert submitted == []
    assert response.parameters['status'] == 'error'


@pytest.mark.asyncio
async def test_event_registration_pins_workflow_identity_before_persistence() -> None:
    from uuid import uuid4

    gateway, submitted = build_gateway()
    spec = dict(
        queue='extract',
        planner='invoices',
        organization_id=str(uuid4()),
        registration_id=str(uuid4()),
        credential_id=str(uuid4()),
    )
    request = {'ref_id': 'doc-42', 'ref_type': 'invoice', 'run_config': {'revision': 7}}
    admitted = await gateway._submit_event_workflow(spec, request)
    assert admitted['job_id'] == submitted[0].id
    data = submitted[0].data
    assert (data['event_source_registration_id'], data['event_credential_id']) == (
        spec['registration_id'],
        spec['credential_id'],
    )
    assert submitted[0]._organization_id == UUID(spec['organization_id'])
    assert 'hitl_scope' not in data
    assert data['metadata']['organization_id'] == spec['organization_id']
    assert data['metadata']['project_id'] == spec['organization_id']
    assert not {'tenant_id', 'workspace_id'} & set(data['metadata'])
    assert data['metadata']['planner'] == 'invoices' and data['run_config'] == {
        'revision': 7
    }
    assert 'api_key' not in data
    assert submitted[0]._job_event_scope == gateway_module.JobEventScope.from_binding(
        spec
    )
    await gateway.handle_job_submit_command(
        {
            **submission_message(),
            'event_credential_id': spec['credential_id'],
            'event_source_registration_id': spec['registration_id'],
            'hitl_scope': {'tenant_id': 'forged'},
            'event_binding': 'invoices',
            'event_origin': {'id': 'untrusted'},
        }
    )
    assert not set(submitted[1].data) & {
        'hitl_scope',
        'event_credential_id',
        'event_source_registration_id',
        'event_binding',
        'event_origin',
    }


async def test_scheduled_review_scope_comes_from_enabled_key_policy(
    monkeypatch,
) -> None:
    from uuid import uuid4

    from marie.auth.api_key_manager import APIKeyManager, KeyGenerator

    monkeypatch.setattr(APIKeyManager, "_keys", {})
    key = KeyGenerator.generate_key('mas_')
    scope = {'organization_id': str(uuid4())}
    APIKeyManager.add_key({'api_key': key, 'name': 'review scheduler', **scope})
    gateway, submitted = build_gateway()
    message = submission_message()
    message.update(api_key=key, hitl_scope={'tenant_id': 'caller'})
    message['metadata']['tenant_id'] = 'caller'
    await gateway.handle_job_submit_command(message)
    assert 'hitl_scope' not in submitted[0].data
    assert str(submitted[0]._organization_id) == scope['organization_id']
    assert 'tenant_id' not in submitted[0].data['metadata']
    assert APIKeyManager.hitl_scope(key) == scope
    APIKeyManager._keys[key]['enabled'] = False
    assert APIKeyManager.hitl_scope(key) is None


async def test_organization_credential_admits_job_without_tenant(monkeypatch):
    from uuid import uuid4

    from marie.auth.api_key_manager import APIKeyManager, KeyGenerator

    monkeypatch.setattr(APIKeyManager, '_keys', {})
    key = KeyGenerator.generate_key('mas_')
    org = str(uuid4())
    APIKeyManager.add_key(
        {'api_key': key, 'name': 'organization job', 'organization_id': org}
    )
    gateway, submitted = build_gateway()
    message = submission_message()
    message['api_key'] = key
    message['metadata'].update(tenant_id=str(uuid4()), workspace_id=str(uuid4()))
    await gateway.handle_job_submit_command(message)
    assert str(submitted[0]._organization_id) == org
    assert 'tenant_id' not in submitted[0].data['metadata']
    assert 'workspace_id' not in submitted[0].data['metadata']


async def test_registration_with_a_narrower_restriction_is_not_admitted():
    from uuid import uuid4

    gateway, submitted = build_gateway()
    spec = dict(
        queue='extract',
        planner='invoices',
        organization_id=str(uuid4()),
        tenant_id=str(uuid4()),
        registration_id=str(uuid4()),
        credential_id=str(uuid4()),
    )
    with pytest.raises(ValueError, match='organization-wide'):
        await gateway._submit_event_workflow(
            spec, {'ref_id': 'doc-42', 'ref_type': 'invoice'}
        )
    assert submitted == []
