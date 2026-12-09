from uuid import uuid4

import pytest

from marie.auth.api_key_manager import (
    EVENT_MANAGEMENT_SCOPE,
    APIKeyManager,
    KeyGenerator,
)
from marie.messaging.publisher import JobEventScope


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setattr(APIKeyManager, '_keys', {})


def conf(prefix: str = 'mau_', **policy) -> dict:
    return dict(name='key', api_key=KeyGenerator.generate_key(prefix), **policy)


def test_bound_key_owns_job_events_for_its_organization_only():
    org = uuid4()
    key = conf(organization_id=str(org), tenant_id=None, workspace_id=None)
    APIKeyManager.add_key(key)
    token = key['api_key']
    assert APIKeyManager.job_event_scope(token) == JobEventScope(org)
    assert APIKeyManager.hitl_scope(token) == {'organization_id': str(org)}
    APIKeyManager._keys[token]['enabled'] = False
    assert APIKeyManager.job_event_scope(token) is None
    assert APIKeyManager.hitl_scope(token) is None


def test_unbound_key_has_no_job_event_scope():
    key = conf(tenant_id=str(uuid4()))
    APIKeyManager.add_key(key)
    assert APIKeyManager.is_valid(key['api_key'])
    assert APIKeyManager.job_event_scope(key['api_key']) is None
    assert APIKeyManager.job_event_scope(None) is None


@pytest.mark.parametrize(
    'restriction',
    [
        {'tenant_id': str(uuid4())},
        {'workspace_id': str(uuid4())},
        {'tenant_id': str(uuid4()), 'workspace_id': str(uuid4())},
    ],
)
def test_restricted_key_cannot_be_bound_to_organization_events(restriction):
    key = conf(organization_id=str(uuid4()), **restriction)
    with pytest.raises(ValueError, match='tenant_id or workspace_id') as caught:
        APIKeyManager.add_key(key)
    assert key['api_key'] not in str(caught.value)
    assert not APIKeyManager.is_valid(key['api_key'])
    assert APIKeyManager.get_keys() == {}


def test_unrelated_key_policies_are_unchanged():
    operator = conf(
        'mas_', scopes=['runtime-observability'], allowed_fabrics=['fabric-a']
    )
    APIKeyManager.add_key(operator)
    token = operator['api_key']
    assert APIKeyManager.can_observe_runtime(token, 'fabric-a')
    assert not APIKeyManager.can_observe_runtime(token, 'fabric-b')
    assert not APIKeyManager.can_observe_runtime(token, 'fabric-a', tenant_id='t')
    assert not APIKeyManager.can_admin_runtime_routing(token, 'fabric-a')

    manager = dict(conf('mas_', scopes=[EVENT_MANAGEMENT_SCOPE]), name='studio')
    APIKeyManager.add_key(manager)
    assert APIKeyManager.can_delegate_event_management(manager['api_key'])
    assert not APIKeyManager.can_delegate_event_management(token)

    for name, rejected in enumerate(
        (
            conf(organization_id=str(uuid4()), scopes=['runtime-observability']),
            conf('mas_', organization_id=str(uuid4()), scopes=[EVENT_MANAGEMENT_SCOPE]),
            conf('mau_', scopes=[EVENT_MANAGEMENT_SCOPE]),
            conf(scopes=['events:read']),
        )
    ):
        with pytest.raises(ValueError):
            APIKeyManager.add_key(dict(rejected, name=f'rejected-{name}'))
    assert len(APIKeyManager.get_keys()) == 2
