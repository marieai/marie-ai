import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from marie.engine.llm_queue import registry

from marie.auth.api_key_manager import APIKeyManager
from marie.serve.runtimes.gateway.marie.llm_dispatch_runtime import (
    GatewayLlmDispatchRuntime,
)


@pytest.mark.parametrize('dispatch_available', [True, False])
async def test_debug_includes_scheduler_after_authorization(
    monkeypatch: pytest.MonkeyPatch, dispatch_available: bool
) -> None:
    from unittest.mock import AsyncMock

    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    monkeypatch.setattr(APIKeyManager, '_keys', {})
    token = 'mas_' + 's' * 54
    APIKeyManager.add_key(
        dict(
            name='scheduler-observer',
            api_key=token,
            scopes=['runtime-observability'],
            allowed_fabrics=['a'],
        )
    )
    scheduler = AsyncMock(
        return_value={
            'scheduler_info': {'running': True, 'paused': False},
            'dispatch': {'pending_confirmations': 2, 'confirmation_limit': 4},
            'job_state_counts_error': 'private database credentials',
            'frontier': {'available': True, 'summary_error': 'private frontier error'},
            'frontier_summary_error': 'private database credentials',
            'unexpected_payload': 'private payload',
        }
    )
    snapshot = AsyncMock(return_value={'fabric_group_id': 'a'})
    if not dispatch_available:
        snapshot.side_effect = registry.SnapshotUnavailable('private dispatch error')
    monkeypatch.setattr(registry, 'read_runtime_snapshot', snapshot)
    app = FastAPI()
    add_runtime_routes(app, lambda: 'a', scheduler_debug=scheduler)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        route = '/api/debug?fabric_group_id=a'
        assert (await client.get(route)).status_code == 401
        scheduler.assert_not_awaited()
        headers = {'Authorization': f'Bearer {token}'}
        response = await client.get('/api/debug?fabric_group_id=b', headers=headers)
        assert response.status_code == 403
        scheduler.assert_not_awaited()
        response = await client.get(route, headers=headers)
        assert response.status_code == 200
        result = response.json()['result']
        assert result['fabric_group_id'] == 'a'
        assert result['scheduler_details_available'] is True
        assert result['scheduler_info']['running'] is True
        assert result['dispatch']['pending_confirmations'] == 2
        assert result['job_state_counts_error'] == 'scheduler_diagnostics_unavailable'
        assert (
            result['frontier']['summary_error'] == 'scheduler_diagnostics_unavailable'
        )
        assert ('llm_dispatch' in result) is dispatch_available
        assert 'private' not in response.text
        scheduler.assert_awaited_once()
        scheduler.reset_mock()
        response = await client.get(
            '/api/llm-dispatch/runtime?fabric_group_id=a', headers=headers
        )
        assert response.status_code == (200 if dispatch_available else 503)
        scheduler.assert_not_awaited()


async def test_debug_scheduler_failure_preserves_dispatch_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    monkeypatch.setattr(APIKeyManager, '_keys', {})
    token = 'mas_' + 's' * 54
    APIKeyManager.add_key(
        dict(
            name='scheduler-observer',
            api_key=token,
            scopes=['runtime-observability'],
            allowed_fabrics=['a'],
        )
    )
    monkeypatch.setattr(
        registry,
        'read_runtime_snapshot',
        AsyncMock(return_value={'fabric_group_id': 'a'}),
    )
    scheduler = AsyncMock(side_effect=RuntimeError('private scheduler error'))
    app = FastAPI()
    add_runtime_routes(app, lambda: 'a', scheduler_debug=scheduler)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.get(
            '/api/debug?fabric_group_id=a', headers={'Authorization': f'Bearer {token}'}
        )
    assert response.status_code == 200
    result = response.json()['result']
    assert result['scheduler_details_available'] is False
    assert result['scheduler_details_error'] == 'scheduler_diagnostics_unavailable'
    assert result['llm_dispatch']['fabric_group_id'] == 'a'
    assert 'private scheduler error' not in response.text


@pytest.mark.parametrize('stalled_component', ['scheduler', 'dispatch'])
async def test_debug_preserves_healthy_component_when_other_times_out(
    monkeypatch: pytest.MonkeyPatch, stalled_component: str
) -> None:
    from unittest.mock import AsyncMock

    from marie.serve.runtimes.gateway.marie import operator_routes

    monkeypatch.setattr(operator_routes, '_DEBUG_SNAPSHOT_TIMEOUT_SECONDS', 0.01)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    token = 'mas_' + 's' * 54
    APIKeyManager.add_key(
        dict(
            name='scheduler-observer',
            api_key=token,
            scopes=['runtime-observability'],
            allowed_fabrics=['a'],
        )
    )
    cancelled = asyncio.Event()

    async def stalled(*_args: object, **_kwargs: object) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    scheduler = AsyncMock(return_value={'scheduler_info': {'running': True}})
    dispatch = AsyncMock(return_value={'fabric_group_id': 'a'})
    if stalled_component == 'scheduler':
        scheduler.side_effect = stalled
    else:
        dispatch.side_effect = stalled
    monkeypatch.setattr(registry, 'read_runtime_snapshot', dispatch)
    app = FastAPI()
    operator_routes.add_runtime_routes(app, lambda: 'a', scheduler_debug=scheduler)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.get(
            '/api/debug?fabric_group_id=a', headers={'Authorization': f'Bearer {token}'}
        )
    assert response.status_code == 200
    assert cancelled.is_set()
    result = response.json()['result']
    assert result['scheduler_details_available'] is (stalled_component != 'scheduler')
    assert ('llm_dispatch' in result) is (stalled_component != 'dispatch')


async def test_target_probe_authorizes_and_works_without_an_active_policy(monkeypatch):
    from unittest.mock import AsyncMock

    from marie.engine.llm_queue import endpoint

    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    monkeypatch.setattr(APIKeyManager, '_keys', {})
    APIKeyManager.add_key(
        dict(
            name='probe-admin',
            api_key='mas_' + 'a' * 54,
            scopes=['runtime-routing-admin'],
            allowed_fabrics=['a'],
        )
    )
    probe = AsyncMock(
        return_value={
            'reachable': False,
            'category': 'connection_failed',
            'latency_ms': 1,
        }
    )
    monkeypatch.setattr(endpoint, 'probe_endpoint_connection', probe)
    app = FastAPI()
    add_runtime_routes(app, lambda: 'a')
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        path = '/api/llm-dispatch/targets/probe?fabric_group_id=a'
        payload = {'base_url': 'http://127.0.0.1:4010/v1', 'allow_loopback': True}
        assert (await client.post(path, json=payload)).status_code == 401
        probe.assert_not_called()
        response = await client.post(
            path, json=payload, headers={'Authorization': 'Bearer mas_' + 'a' * 54}
        )
        assert response.status_code == 200
        assert response.json()['result']['vantage'] == 'gateway'
        assert response.json()['result']['reachable'] is False
        assert response.json()['result']['checked_at']
        probe.assert_awaited_once()
        response = await client.post(
            path,
            json={**payload, 'allow_loopback': False},
            headers={'Authorization': 'Bearer mas_' + 'a' * 54},
        )
        assert response.json()['result']['category'] == 'address_not_allowed'
        assert probe.await_count == 1


async def test_failure_report_requires_observer_scope_and_preserves_event_identity(
    monkeypatch,
):
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    monkeypatch.setattr(APIKeyManager, '_keys', {})
    APIKeyManager.add_key(
        dict(
            name='report-reader',
            api_key='mas_' + 'r' * 54,
            scopes=['runtime-observability'],
            allowed_fabrics=['a'],
        )
    )
    reads = []

    async def report(job_id, history_id):
        reads.append((job_id, history_id))
        if history_id == 999:
            raise LookupError('Event not found')
        if history_id == 998:
            raise RuntimeError('private database error')
        return {'selected_event': {'history_id': history_id}, 'job': {'job_id': job_id}}

    app = FastAPI()
    add_runtime_routes(app, lambda: 'a', failure_report_reader=report)
    job_id = '06a68ba1-5890-7896-8000-30e4db21aeef'
    route = f'/api/operations/jobs/{job_id}/failure-report'
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.get(
            route, params={'fabric_group_id': 'a', 'history_id': 912}
        )
        assert response.status_code == 401 and reads == []
        headers = {'Authorization': 'Bearer mas_' + 'r' * 54}
        response = await client.get(
            route, params={'fabric_group_id': 'b', 'history_id': 912}, headers=headers
        )
        assert response.status_code == 403 and reads == []
        response = await client.get(
            route, params={'fabric_group_id': 'a', 'history_id': 912}, headers=headers
        )
        assert response.status_code == 200
        assert response.json()['result']['selected_event']['history_id'] == 912
        assert reads == [(job_id, 912)]
        response = await client.get(
            route, params={'fabric_group_id': 'a', 'history_id': 999}, headers=headers
        )
        assert response.status_code == 404
        response = await client.get(
            route, params={'fabric_group_id': 'a', 'history_id': 998}, headers=headers
        )
        assert response.status_code == 503 and 'private' not in response.text
        response = await client.get(
            route, params={'fabric_group_id': 'a', 'history_id': -1}, headers=headers
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_operator_routes_authorize_before_any_snapshot_or_debug_read(monkeypatch):
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    app = FastAPI()
    reads = []

    async def snapshot(**kwargs):
        reads.append(kwargs)
        return {'fabric_group_id': kwargs['fabric_group_id']}

    monkeypatch.setattr(registry, 'read_runtime_snapshot', snapshot)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    for name, policy in [
        ('inference', {}),
        ('wrong', {'allowed_fabrics': ['b']}),
        ('operator', {'allowed_fabrics': ['a']}),
    ]:
        APIKeyManager.add_key(
            dict(
                name=name,
                api_key='mas_' + name[0] * 54,
                scopes=[] if name == 'inference' else ['runtime-observability'],
                **policy,
            )
        )
    add_runtime_routes(
        app,
        lambda: 'a',
        gateway_debug=lambda: {
            'llm_dispatch': {'enabled': True, 'mode': 'queued-dispatch'}
        },
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        for route in ['/api/llm-dispatch/runtime', '/api/debug']:
            for token, expected in [
                (None, 401),
                ('mas_' + 'i' * 54, 403),
                ('mas_' + 'w' * 54, 403),
            ]:
                headers = {'Authorization': 'Bearer ' + token} if token else {}
                response = await client.get(
                    route + '?fabric_group_id=a', headers=headers
                )
                assert response.status_code == expected
                assert reads == []
            headers = {'Authorization': 'Bearer mas_' + 'o' * 54}
            response = await client.get(
                route + '?fabric_group_id=a&tenant_id=org', headers=headers
            )
            assert response.status_code == 403 and reads == []
            response = await client.get(route + '?fabric_group_id=b', headers=headers)
            assert response.status_code == 403 and reads == []
            response = await client.get(route + '?fabric_group_id=a', headers=headers)
            assert response.status_code == 200
            if route == '/api/debug':
                assert response.json()['result']['gateway'] == {
                    'llm_dispatch': {
                        'enabled': True,
                        'mode': 'queued-dispatch',
                    }
                }
            assert reads.pop()['fabric_group_id'] == 'a'

        async def failing(**kwargs):
            raise registry.SnapshotUnavailable('PHI raw secret')

        monkeypatch.setattr(registry, 'read_runtime_snapshot', failing)
        response = await client.get(
            '/api/llm-dispatch/runtime?fabric_group_id=a', headers=headers
        )
        assert response.status_code == 503
        assert 'secret' not in response.text
        assert response.json()['correlation_id']

        response = await client.get('/api/debug?fabric_group_id=a', headers=headers)
        assert response.status_code == 503
        assert response.json()['gateway'] == {
            'llm_dispatch': {
                'enabled': True,
                'mode': 'queued-dispatch',
            }
        }


@pytest.mark.asyncio
async def test_debug_keeps_gateway_mode_when_routing_diagnostics_are_unavailable(
    monkeypatch,
):
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    class Repository:
        def load_routing_diagnostics(self, *_args):
            raise RuntimeError('database unavailable')

    async def snapshot(**_kwargs):
        return {}

    monkeypatch.setattr(registry, 'read_runtime_snapshot', snapshot)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    token = 'mas_' + 'd' * 54
    APIKeyManager.add_key(
        {
            'name': 'debug',
            'api_key': token,
            'scopes': ['runtime-observability'],
            'allowed_fabrics': ['a'],
        }
    )
    app = FastAPI()
    add_runtime_routes(
        app,
        lambda: 'a',
        lambda: Repository(),
        gateway_debug=lambda: {
            'llm_dispatch': {'enabled': False, 'mode': 'direct-batch'}
        },
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.get(
            '/api/debug?fabric_group_id=a',
            headers={'Authorization': f'Bearer {token}'},
        )

    assert response.status_code == 503
    assert response.json()['gateway'] == {
        'llm_dispatch': {'enabled': False, 'mode': 'direct-batch'}
    }


@pytest.mark.asyncio
async def test_routing_policy_routes_require_admin_scope(monkeypatch):
    from marie.engine.llm_queue.admission_policy import AdmissionPolicy

    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    policy = AdmissionPolicy.from_rows(
        'a',
        3,
        [
            {
                'pool_id': 'default',
                'enabled': True,
                'metadata': {
                    'admission': {
                        'schema_version': 1,
                        'priority': 1_000_000,
                        'accepting': True,
                        'match': {},
                    }
                },
            }
        ],
    )
    calls = []

    class Repository:
        def load_active_admission_policy(self, fabric_group_id):
            calls.append(('preview', fabric_group_id))
            return policy

        def activate_admission_policy(self, fabric_group_id, actor_id):
            calls.append(('activate', fabric_group_id, actor_id))
            return SimpleNamespace(
                fabric_group_id=fabric_group_id,
                generation=4,
                policy_digest='d' * 64,
                activated_by=actor_id,
            )

        def activate_policy_revision(
            self, fabric_group_id, generation, actor_id, *, expected_generation
        ):
            calls.append(
                ('revision', fabric_group_id, generation, actor_id, expected_generation)
            )
            return SimpleNamespace(
                fabric_group_id=fabric_group_id,
                generation=generation,
                policy_digest='d' * 64,
                activated_by=actor_id,
            )

    app = FastAPI()
    repository = Repository()
    add_runtime_routes(app, lambda: 'a', lambda: repository)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    observer = 'mas_' + 'o' * 54
    admin = 'mas_' + 'a' * 54
    APIKeyManager.add_key(
        {
            'name': 'observer',
            'api_key': observer,
            'scopes': ['runtime-observability'],
            'allowed_fabrics': ['a'],
        }
    )
    APIKeyManager.add_key(
        {
            'name': 'routing-admin',
            'api_key': admin,
            'scopes': ['runtime-routing-admin'],
            'allowed_fabrics': ['a'],
        }
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/llm-dispatch/policy/preview?fabric_group_id=a',
            headers={'Authorization': f'Bearer {observer}'},
            json={'facts': {'document.effective_page_count': 3}},
        )
        assert response.status_code == 403
        assert calls == []

        response = await client.post(
            '/api/llm-dispatch/policy/preview?fabric_group_id=a',
            headers={'Authorization': f'Bearer {admin}'},
            json={'facts': {'document.effective_page_count': 3}},
        )
        assert response.status_code == 200
        assert response.json()['result'] == {
            'pool_id': 'default',
            'priority': 1_000_000,
            'policy_generation': 3,
            'policy_digest': policy.policy_digest,
            'rule_digest': policy.rules[0].rule_digest,
            'matched_facts': [],
        }
        assert 'effective_page_count' not in response.text

        response = await client.post(
            '/api/llm-dispatch/policy/activate?fabric_group_id=a',
            headers={'Authorization': f'Bearer {admin}'},
        )
        assert response.status_code == 200
        assert response.json()['result']['generation'] == 4
        response = await client.post(
            '/api/llm-dispatch/policy/activate?fabric_group_id=a',
            headers={'Authorization': f'Bearer {observer}'},
            json={'generation': 3, 'expected_generation': 4},
        )
        assert response.status_code == 403
        response = await client.post(
            '/api/llm-dispatch/policy/activate?fabric_group_id=a',
            headers={'Authorization': f'Bearer {admin}'},
            json={'generation': 3, 'expected_generation': 4},
        )
        assert response.status_code == 200
        assert response.json()['result']['generation'] == 3
    assert calls == [
        ('preview', 'a'),
        ('activate', 'a', 'routing-admin'),
        ('revision', 'a', 3, 'routing-admin', 4),
    ]


@pytest.mark.asyncio
async def test_routing_override_uses_admin_scope_and_records_audit_fields(monkeypatch):
    from marie.engine.llm_queue.admission_policy import AdmissionPolicy

    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    policy = AdmissionPolicy.from_rows(
        'a',
        3,
        [
            {
                'pool_id': 'document-small',
                'enabled': True,
                'metadata': {
                    'admission': {
                        'schema_version': 1,
                        'priority': 1_000_000,
                        'accepting': True,
                        'match': {},
                    },
                    'llm_dispatch': {
                        'schema_version': 1,
                        'endpoint_group_id': 'primary',
                        'revision': 'r1',
                    },
                },
            }
        ],
    )
    calls = []

    class Repository:
        def load_active_admission_policy(self, fabric_group_id):
            assert fabric_group_id == 'a'
            return policy

    async def submitter(submission, fabric, pool, actor, reason):
        calls.append((submission, fabric, pool, actor, reason))
        return {'status': 'ok', 'job_id': 'job-1'}

    app = FastAPI()
    add_runtime_routes(app, lambda: 'a', lambda: Repository(), submitter)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    observer = 'mas_' + 'o' * 54
    admin = 'mas_' + 'a' * 54
    APIKeyManager.add_key(
        {
            'name': 'observer',
            'api_key': observer,
            'scopes': ['runtime-observability'],
            'allowed_fabrics': ['a'],
        }
    )
    APIKeyManager.add_key(
        {
            'name': 'routing-admin',
            'api_key': admin,
            'scopes': ['runtime-routing-admin'],
            'allowed_fabrics': ['a'],
        }
    )
    body = {
        'pool_id': 'document-small',
        'reason': 'qualification replay',
        'submission': {'action': 'submit'},
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/llm-dispatch/routing/override?fabric_group_id=a',
            headers={'Authorization': f'Bearer {observer}'},
            json=body,
        )
        assert response.status_code == 403
        assert calls == []

        response = await client.post(
            '/api/llm-dispatch/routing/override?fabric_group_id=a',
            headers={'Authorization': f'Bearer {admin}'},
            json=body,
        )

    assert response.status_code == 200
    assert response.json()['result']['job_id'] == 'job-1'
    assert calls == [
        (
            {'action': 'submit'},
            'a',
            'document-small',
            'routing-admin',
            'qualification replay',
        )
    ]


@pytest.mark.asyncio
async def test_routing_override_rejects_blank_reason(monkeypatch):
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    app = FastAPI()
    admin = 'mas_' + 'a' * 54
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    APIKeyManager.add_key(
        {
            'name': 'routing-admin',
            'api_key': admin,
            'scopes': ['runtime-routing-admin'],
            'allowed_fabrics': ['a'],
        }
    )
    add_runtime_routes(app, lambda: 'a', lambda: SimpleNamespace())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/llm-dispatch/routing/override?fabric_group_id=a',
            headers={'Authorization': f'Bearer {admin}'},
            json={
                'pool_id': 'document-small',
                'reason': '   ',
                'submission': {'action': 'submit'},
            },
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_runtime_joins_exact_fabric_database_diagnostics(monkeypatch):
    from marie.serve.runtimes.gateway.marie import operator_routes

    add_runtime_routes = operator_routes.add_runtime_routes
    monkeypatch.setattr(
        operator_routes.admission_routing_metrics,
        'snapshot',
        lambda _fabric: {'available': False},
    )

    class Repository:
        def load_routing_diagnostics(self, fabric_group_id, limit):
            assert (fabric_group_id, limit) == ('a', 25)
            return {
                'scheduler_config': {'generation': 5, 'policy': 'drr', 'pools': []},
                'policy': {
                    'desired_generation': 5,
                    'desired_digest': 'b' * 64,
                },
                'routing': {
                    'projection_pending_count': 2,
                    'matched': {'automatic': 9},
                    'rejected': {'routing_facts_missing': 2},
                },
                'pools': [
                    {
                        'pool_id': 'document-small',
                        'accepted': 11,
                        'completed': 6,
                        'drain_references': 5,
                    }
                ],
                'pool_count': 1,
                'pools_truncated': False,
                'recent_routes': [
                    {
                        'job_id': 'job-1',
                        'work_unit_id': 'work-1',
                        'policy_generation': 5,
                        'policy_digest': 'b' * 64,
                        'rule_digest': 'c' * 64,
                        'effective_page_count': 4,
                        'pool_id': 'document-small',
                        'endpoint_group_id': 'primary',
                        'endpoint_revision': 'r1',
                        'estimator_version': 'page-count-v1',
                        'routing_source': 'automatic',
                        'projection_state': 'projected',
                    }
                ],
                'recent_routes_truncated': False,
            }

    async def snapshot(**kwargs):
        assert kwargs == {'fabric_group_id': 'a', 'limit': 25}
        return {
            'fabric_group_id': 'a',
            'policy': {
                'observed_generation': 4,
                'observed_digest': 'a' * 64,
            },
            'pools': [
                {
                    'pool_id': 'document-small',
                    'state_counts': {
                        'ready': 3,
                        'claimed': 1,
                        'running': 1,
                        'unknown': 0,
                    },
                    'drain_references': 5,
                }
            ],
        }

    app = FastAPI()
    add_runtime_routes(app, lambda: 'a', lambda: Repository())
    monkeypatch.setattr(registry, 'read_runtime_snapshot', snapshot)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    token = 'mas_' + 'o' * 54
    APIKeyManager.add_key(
        {
            'name': 'observer',
            'api_key': token,
            'scopes': ['runtime-observability'],
            'allowed_fabrics': ['a'],
        }
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.get(
            '/api/llm-dispatch/runtime?fabric_group_id=a&limit=25',
            headers={'Authorization': f'Bearer {token}'},
        )

    assert response.status_code == 200
    result = response.json()['result']
    assert result['policy']['desired_generation'] == 5
    assert result['policy']['observed_generation'] == 4
    assert result['policy']['synchronized'] is False
    assert result['scheduler_config'] == {'generation': 5, 'policy': 'drr', 'pools': []}
    assert result['routing']['projection_pending_count'] == 2
    assert result['pools'][0]['accepted'] == 11
    assert result['pools'][0]['state_counts']['running'] == 1
    assert result['pools'][0]['drain_references'] == {
        'postgres': 5,
        'valkey': 5,
        'total': 10,
    }
    assert result['recent_routes'][0]['rule_digest'] == 'c' * 64
    assert result['recent_routes_truncated'] is False


@pytest.mark.asyncio
async def test_routing_resource_preflight_fails_closed_and_reports_references(
    monkeypatch,
):
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    class Repository:
        def routing_resource_references(self, **kwargs):
            assert kwargs == {
                'fabric_group_id': 'a',
                'resource_type': 'pool',
                'resource_id': 'document-small',
                'revision': None,
                'limit': 25,
            }
            return {'postgres': 3, 'samples': ['work-1'], 'truncated': True}

    monkeypatch.setattr(
        registry,
        'routing_resource_references',
        lambda **kwargs: {'valkey': 2, 'ready': 1, 'active': 1},
    )
    app = FastAPI()
    add_runtime_routes(app, lambda: 'a', lambda: Repository())
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    observer = 'mas_' + 'o' * 54
    admin = 'mas_' + 'a' * 54
    APIKeyManager.add_key(
        {
            'name': 'observer',
            'api_key': observer,
            'scopes': ['runtime-observability'],
            'allowed_fabrics': ['a'],
        }
    )
    APIKeyManager.add_key(
        {
            'name': 'admin',
            'api_key': admin,
            'scopes': ['runtime-routing-admin'],
            'allowed_fabrics': ['a'],
        }
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/llm-dispatch/resources/check?fabric_group_id=a',
            headers={'Authorization': f'Bearer {observer}'},
            json={'resource_type': 'pool', 'resource_id': 'document-small'},
        )
        assert response.status_code == 403
        response = await client.post(
            '/api/llm-dispatch/resources/check?fabric_group_id=a',
            headers={'Authorization': f'Bearer {admin}'},
            json={'resource_type': 'pool', 'resource_id': 'document-small'},
        )

    assert response.status_code == 409
    assert response.json()['detail'] == {
        'category': 'routing_resource_in_use',
        'references': {
            'postgres': 3,
            'samples': ['work-1'],
            'truncated': True,
            'valkey': 2,
            'ready': 1,
            'active': 1,
            'total': 5,
        },
    }


@pytest.mark.asyncio
async def test_routing_resource_preflight_never_treats_truncation_as_zero(monkeypatch):
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    repository = SimpleNamespace(
        routing_resource_references=lambda **_kwargs: {
            'postgres': 0,
            'samples': [],
            'truncated': False,
        }
    )
    monkeypatch.setattr(
        registry,
        'routing_resource_references',
        lambda **_kwargs: {
            'valkey': 0,
            'ready': 0,
            'active': 0,
            'truncated': True,
        },
    )
    app = FastAPI()
    add_runtime_routes(app, lambda: 'a', lambda: repository)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    token = 'mas_' + 'a' * 54
    APIKeyManager.add_key(
        {
            'name': 'admin',
            'api_key': token,
            'scopes': ['runtime-routing-admin'],
            'allowed_fabrics': ['a'],
        }
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/llm-dispatch/resources/check?fabric_group_id=a',
            headers={'Authorization': f'Bearer {token}'},
            json={'resource_type': 'policy_generation', 'resource_id': '4'},
        )

    assert response.status_code == 503
    assert response.json()['detail'] == 'routing_reference_state_incomplete'


def test_runtime_fingerprint_ignores_age_but_retains_state():
    from marie.serve.runtimes.servers.marie_gateway import (
        _llm_dispatch_runtime_event_fingerprint as fingerprint,
    )

    first = {
        'live_requests': [
            {'request_id': 'a', 'submitted_at': 1, 'inflight_age_seconds': 5}
        ],
        'observed_at': 1,
    }
    second = {
        'live_requests': [
            {'request_id': 'a', 'submitted_at': 1, 'inflight_age_seconds': 10}
        ],
        'observed_at': 2,
    }
    assert fingerprint(first) == fingerprint(second)
    second['live_requests'][0]['submitted_at'] = 2
    assert fingerprint(first) != fingerprint(second)


@pytest.fixture
def mounted_gateway_app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    from types import CodeType, FunctionType

    from marie.serve.runtimes.servers import marie_gateway

    # Install the actual gateway REST closure without starting external services.
    code = next(
        value
        for value in marie_gateway.MarieServerGateway.__init__.__code__.co_consts
        if isinstance(value, CodeType) and value.co_name == '_extend_rest_function'
    )
    gateway = SimpleNamespace(
        args={},
        event_router=None,
        llm_dispatch_runtime=SimpleNamespace(
            config=SimpleNamespace(fabric_group_id='a')
        ),
    )
    cell = (lambda: gateway).__closure__[0]
    install_routes = FunctionType(code, vars(marie_gateway), closure=(cell,))
    for name in (
        'register_wasm_routes',
        'register_blueprint_routes',
        'register_kb_routes',
    ):
        monkeypatch.setattr(marie_gateway, name, lambda *args: None)
    return install_routes(FastAPI())


@pytest.mark.parametrize('tags', [None, ['review', 'delivery']])
async def test_mounted_gateway_registers_planner_from_json(
    mounted_gateway_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    tags: list[str] | None,
) -> None:
    from marie.query_planner.base import QueryPlanRegistry

    for attr in ('_plans', '_metadata', '_id_to_name'):
        monkeypatch.setattr(QueryPlanRegistry, attr, {})
    monkeypatch.setattr(QueryPlanRegistry, '_storage_path', None)
    plan = {
        'nodes': [
            {
                'task_id': '01930d8c-0000-7000-8000-000000000000',
                'query_str': 'Start',
                'dependencies': [],
                'node_type': 'COMPUTE',
                'definition': {'method': 'NOOP', 'endpoint': 'noop'},
            }
        ]
    }
    body = {'plan': plan}
    if tags is not None:
        body['tags'] = tags
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mounted_gateway_app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/planners',
            params={'name': 'studio-review', 'version': '1.2.0'},
            json=body,
        )
        assert response.status_code == 201, response.text
        stored = await client.get('/api/planners/studio-review')
    assert stored.status_code == 200
    planner = stored.json()
    assert planner['plan_definition'] == plan
    assert planner['version'] == '1.2.0'
    assert planner['tags'] == (tags or [])


@pytest.mark.asyncio
async def test_mounted_gateway_operator_auth_envelope_and_challenge(
    monkeypatch, mounted_gateway_app
):
    app = mounted_gateway_app
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    APIKeyManager.add_key(dict(name='inference', api_key='mas_' + 'i' * 54))

    async def unexpected_read(**kwargs):
        pytest.fail('unauthorized operator read')

    monkeypatch.setattr(registry, 'read_runtime_snapshot', unexpected_read)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        for route in ('/api/llm-dispatch/runtime', '/api/debug'):
            response = await client.get(route + '?fabric_group_id=a')
            assert response.status_code == 401
            assert response.json() == {
                'status': 'error',
                'message': 'authentication_required',
            }
            assert response.headers.get('www-authenticate') == 'Bearer'
            response = await client.get(
                route + '?fabric_group_id=a',
                headers={'Authorization': 'Bearer mas_' + 'i' * 54},
            )
            assert response.status_code == 403
            assert response.json() == {
                'status': 'error',
                'message': 'runtime_observability_forbidden',
            }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'runtime_config,explicit,queued,expected',
    [
        ({'fabric_group_id': 'runtime'}, None, None, 'runtime'),
        (
            {
                'scheduler': {'fabric_group_id': 'scheduler'},
                'fabric_group_id': 'runtime',
            },
            None,
            'queue',
            'scheduler',
        ),
        ({'fabric_group_id': 'runtime'}, 'explicit', 'queue', 'explicit'),
        ({}, None, 'queue', 'queue'),
        ({}, None, None, 'default'),
    ],
)
async def test_disabled_effective_fabric_reaches_scheduler_operator_and_events(
    monkeypatch, runtime_config, explicit, queued, expected
):
    from marie.engine.llm_queue.config import LlmQueueRuntimeConfig

    from marie.serve.runtimes.gateway.marie import llm_dispatch_runtime as module
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes
    from marie.serve.runtimes.servers.marie_gateway import (
        _llm_dispatch_runtime_event_message,
    )

    selected = []
    monkeypatch.setattr(
        module,
        '_build_scheduler_config_source',
        lambda **kwargs: selected.append(kwargs['fabric_group_id']),
    )
    runtime = GatewayLlmDispatchRuntime(
        config=runtime_config,
        fabric_group_id=explicit,
        queue_config=LlmQueueRuntimeConfig(enabled=False, fabric_group_id=queued),
    )
    assert selected == []
    assert runtime.config.fabric_group_id == expected
    event = _llm_dispatch_runtime_event_message(
        snapshot={'runtime_summary': {}, 'live_requests': [], 'dispatchers': []},
        queue_config=runtime.config,
    )
    assert event.payload['fabric_group_id'] == expected
    app = FastAPI()
    add_runtime_routes(app, lambda: runtime.config.fabric_group_id)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    token = 'mas_' + 'x' * 54
    APIKeyManager.add_key(
        dict(
            name='operator',
            api_key=token,
            scopes=['runtime-observability'],
            allowed_fabrics=[expected],
        )
    )

    async def snapshot(**kwargs):
        return {'fabric_group_id': kwargs['fabric_group_id']}

    monkeypatch.setattr(registry, 'read_runtime_snapshot', snapshot)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.get(
            '/api/llm-dispatch/runtime',
            params={'fabric_group_id': expected},
            headers={'Authorization': 'Bearer ' + token},
        )
        assert response.status_code == 200
        response = await client.get(
            '/api/llm-dispatch/runtime?fabric_group_id=other',
            headers={'Authorization': 'Bearer ' + token},
        )
        assert response.status_code == 403


@pytest.mark.asyncio
async def test_environment_fabric_reaches_runtime_and_operator(monkeypatch):
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    monkeypatch.setenv('LLM_QUEUE_FABRIC_GROUP_ID', 'env-fabric')
    runtime = GatewayLlmDispatchRuntime()
    assert runtime.config.fabric_group_id == 'env-fabric'
    app = FastAPI()
    add_runtime_routes(app, lambda: runtime.config.fabric_group_id)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    token = 'mas_' + 'x' * 54
    APIKeyManager.add_key(
        dict(
            name='operator',
            api_key=token,
            scopes=['runtime-observability'],
            allowed_fabrics=['env-fabric'],
        )
    )

    async def snapshot(**kwargs):
        return {'fabric_group_id': kwargs['fabric_group_id']}

    monkeypatch.setattr(registry, 'read_runtime_snapshot', snapshot)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        assert (
            await client.get(
                '/api/llm-dispatch/runtime?fabric_group_id=env-fabric',
                headers={'Authorization': 'Bearer ' + token},
            )
        ).status_code == 200


@pytest.mark.asyncio
async def test_queued_runtime_preserves_conflicting_fabric_rejection(monkeypatch):
    from marie.engine.llm_queue.config import LlmQueueRuntimeConfig

    from marie.excepts import RuntimeFailToStart

    monkeypatch.setenv('LLM_QUEUE_FABRIC_GROUP_ID', 'env-fabric')
    runtime = GatewayLlmDispatchRuntime(
        config={'fabric_group_id': 'runtime-fabric'},
        queue_config=LlmQueueRuntimeConfig(enabled=True, fabric_group_id='env-fabric'),
    )
    with pytest.raises(RuntimeFailToStart):
        await runtime.start()
    assert runtime.health()['last_error'] == 'dispatch_start_failed'


@pytest.mark.asyncio
async def test_release_hold_requires_admin_scope_and_maps_outcomes(monkeypatch):
    from marie.serve.runtimes.gateway.marie.operator_routes import add_runtime_routes

    app = FastAPI()
    add_runtime_routes(app, lambda: 'a')
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    observer = 'mas_' + 'o' * 54
    admin = 'mas_' + 'a' * 54
    APIKeyManager.add_key(
        {
            'name': 'observer',
            'api_key': observer,
            'scopes': ['runtime-observability'],
            'allowed_fabrics': ['a'],
        }
    )
    APIKeyManager.add_key(
        {
            'name': 'routing-admin',
            'api_key': admin,
            'scopes': ['runtime-routing-admin'],
            'allowed_fabrics': ['a'],
        }
    )
    outcomes = {'1' * 32: 'settled', '2' * 32: 'missing', '3' * 32: 'in_flight'}
    calls = []

    def release(fabric_group_id, attempt_id):
        calls.append((fabric_group_id, attempt_id))
        return outcomes[attempt_id]

    monkeypatch.setattr(registry, 'release_held_reservation', release)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:

        def post(attempt_id, token):
            return client.post(
                f'/api/llm-dispatch/holds/{attempt_id}/release',
                params={'fabric_group_id': 'a'},
                headers={'Authorization': f'Bearer {token}'},
            )

        assert (await post('1' * 32, observer)).status_code == 403
        assert calls == []
        response = await post('1' * 32, admin)
        assert response.status_code == 200
        assert response.json()['result'] == {
            'attempt_id': '1' * 32,
            'disposition': 'settled',
        }
        assert (await post('2' * 32, admin)).status_code == 404
        assert (await post('3' * 32, admin)).status_code == 409
        assert (await post('not-an-id!', admin)).status_code == 400
        assert calls == [('a', '1' * 32), ('a', '2' * 32), ('a', '3' * 32)]
