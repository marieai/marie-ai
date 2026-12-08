from __future__ import annotations

import pytest
from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.agent import AgentExecutor
from tests.agent.reply_model import ReplyModel


@pytest.mark.asyncio
@pytest.mark.parametrize('doc_text', [None, 'Existing document'])
async def test_local_executor_keeps_existing_document_and_content_items(doc_text):
    model = ReplyModel('received')
    worker = AgentExecutor(model=model)
    docs = DocList[TextDoc]([TextDoc(text=doc_text)] if doc_text else [])
    await worker.execute_endpoint(
        docs,
        {
            'payload': {'op_params': {'task': 'Incidental metadata'}},
            'content_items': [{'text': 'Existing content'}],
        },
    )
    text = [block['text'] for block in model.requests[0][0]['content']]
    assert text == ([doc_text] if doc_text else []) + ['Existing content']


def test_signed_deployment_settings_survive_agent_config_yaml_roundtrip(tmp_path):
    from marie.executor.agent.config import AgentConfig

    config = AgentConfig(
        firecracker={
            'supervisor_socket': tmp_path / 'control',
            'profile_dir': tmp_path / 'profile',
            'profile_digest': 'a' * 64,
            'profile_public_key': 'deployment-public-key',
        }
    )
    config_file = tmp_path / 'agent.yaml'
    config.to_yaml(config_file)
    assert AgentConfig.from_yaml(config_file).firecracker == config.firecracker


@pytest.fixture
def isolated_registration(tmp_path, monkeypatch):
    # Route discovery and rejection happen before a guest or model is acquired.
    from marie.executor.agent import firecracker

    monkeypatch.setattr(
        firecracker, 'load_profile', lambda *args, **kwargs: {'model': 'fixture'}
    )
    return {
        'supervisor_socket': str(tmp_path / 'control'),
        'profile_dir': str(tmp_path),
        'profile_digest': 'a' * 64,
        'profile_public_key': 'fixture',
    }


@pytest.mark.asyncio
async def test_discovery_only_advertises_execution_and_health_for_isolated_workers(
    isolated_registration,
):
    from marie.serve.executors import __dry_run_endpoint__
    from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler

    local = AgentExecutor()
    isolated = AgentExecutor(firecracker=isolated_registration)
    worker = object.__new__(WorkerRequestHandler)
    worker._executor, worker.logger = isolated, isolated.logger
    discovery = await worker.endpoint_discovery(None, None)
    assert set(discovery.endpoints) == {
        '/agent/execute',
        '/status',
        __dry_run_endpoint__,
    }
    assert set(isolated._get_endpoint_models_dict()) == set(discovery.endpoints)
    assert {'/chat', '/agent/run', '/agent/execute-reviewed'} <= set(local.requests)
    assert set(AgentExecutor().requests) == set(local.requests)


@pytest.mark.parametrize(
    'overrides',
    [
        {'tools': ['calculator']},
        {'model': ReplyModel('local')},
        {'dynamic_batching': {'/agent/execute': {'preferred_batch_size': 5}}},
    ],
)
def test_incompatible_isolated_deployment_fails_at_registration(
    isolated_registration, overrides
):
    with pytest.raises(ValueError, match='Firecracker'):
        AgentExecutor(firecracker=isolated_registration, **overrides)


def test_isolated_deployment_refuses_rebinding_a_local_method_as_execution(
    isolated_registration,
):
    with pytest.raises(ValueError, match='Firecracker'):
        AgentExecutor(
            firecracker=isolated_registration,
            requests={'/agent/execute': 'chat_endpoint'},
        )
