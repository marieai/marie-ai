"""Pinned package grants, legacy defaults and model-visible tool descriptions."""

import json
from copy import deepcopy
from uuid import uuid4

import pytest

from deploy.marie_sandbox.protocol import invocation
from deploy.marie_sandbox.tool_contract import assigned_tools, effective_tool_ids
from marie.executor.agent.repository_tools import call_repository_tool, tool_descriptors
from marie.executor.agent.sandbox_allocation import snapshot

A, B = str(uuid4()), str(uuid4())


def test_locked_and_step_specific_grants():
    assert effective_tool_ids({'tools': []}, []) == {}
    with pytest.raises(ValueError, match='does not allow'):
        effective_tool_ids({'tools': []}, [A])
    saved = {'tools': [{'toolId': A, 'enabled': True}], 'allowStepTools': False}
    with pytest.raises(ValueError, match='does not allow'):
        effective_tool_ids(saved, [B])
    assert effective_tool_ids(saved, []) == {A: False}

    saved['allowStepTools'] = True
    assert effective_tool_ids(saved, [B]) == {A: False, B: True}
    assert effective_tool_ids(saved, []) == {A: False}
    saved['tools'][0]['enabled'] = False
    with pytest.raises(ValueError, match='assigned tool'):
        effective_tool_ids(saved, [A])
    assert effective_tool_ids(saved, []) == {}


@pytest.mark.parametrize(
    'manifest',
    [
        {'tools': [{'toolId': A, 'enabled': 1}]},
        {'tools': [{'toolId': A, 'enabled': True, 'url': 'unexpected'}]},
        {'tools': [{'toolId': A, 'enabled': False}] * 2},
        {'tools': [{'toolId': 'bogus', 'enabled': True}]},
        {'tools': [], 'allowStepTools': 1},
    ],
)
def test_invalid_assignments(manifest):
    with pytest.raises(ValueError):
        assigned_tools(manifest)


def test_tool_limits_apply_to_combined_grant():
    saved = {
        'tools': [{'toolId': str(uuid4()), 'enabled': True} for _ in range(32)],
        'allowStepTools': True,
    }
    with pytest.raises(ValueError, match='32'):
        effective_tool_ids(saved, [A])
    with pytest.raises(ValueError, match='Duplicate'):
        effective_tool_ids({'tools': [], 'allowStepTools': True}, [A, A])


def test_installed_tool_descriptors_and_input_contract():
    grants = [{'toolId': A, 'binding': 'get_node_defaults', 'fromStep': False}]
    descriptors = tool_descriptors(grants)
    payload = dict(
        workload='repository-agent',
        task='review',
        system_message='review',
        tools=descriptors,
    )
    assert invocation(json.dumps(payload).encode())['tools'] == descriptors
    assert (
        call_repository_tool('get_node_defaults', {'method': 'BRANCH'})[
            'evaluation_mode'
        ]
        == 'first_match'
    )
    with pytest.raises(ValueError, match='Invalid arguments'):
        call_repository_tool(
            'get_node_defaults', {'method': 'BRANCH', 'url': 'unexpected'}
        )
    with pytest.raises(ValueError, match='No installed handler'):
        call_repository_tool('other', {})
    with pytest.raises(ValueError, match='Duplicate'):
        tool_descriptors(grants + [{**grants[0], 'toolId': B}])
    with pytest.raises(ValueError, match='Only saved agents'):
        invocation(json.dumps({**payload, 'workload': 'default'}).encode())


def test_claim_digest_covers_additions_and_grants():
    meta = {
        'on': 'agent_executor://agent/execute',
        'agent_package_digest': 'a' * 64,
        'op_params': {
            'workload': 'repository-agent',
            'agent_id': str(uuid4()),
            'task': 'Review',
            'step_tool_ids': [A],
        },
        'agent_tool_grants': [
            {'toolId': A, 'binding': 'get_node_types', 'fromStep': True}
        ],
    }
    original = snapshot({'metadata': meta})
    changed = deepcopy(meta)
    changed['op_params']['step_tool_ids'] = [B]
    assert snapshot({'metadata': changed}) != original
    changed = deepcopy(meta)
    changed['agent_tool_grants'][0]['binding'] = 'get_node_defaults'
    assert snapshot({'metadata': changed}) != original


async def test_admission_replaces_caller_grants_and_rejects_locked_additions(
    monkeypatch,
):
    from unittest.mock import AsyncMock

    from marie.scheduler.agent_models import bind_agent_models

    org, agent = uuid4(), uuid4()
    digest = 'c' * 64
    manifest = {'modelId': 'canary', 'tools': [], 'modelSettings': {}, 'output': 'text'}
    monkeypatch.setattr(
        'marie.scheduler.repository_agents.read_package',
        lambda *_: (json.dumps(manifest).encode(), b''),
    )

    async def fetch(query, *args):
        if 'SELECT package_digest FROM' in query:
            return digest
        if (
            'to_regprocedure' in query
            or 'single_agent_package_enabled' in query
            or 'agent_package_model_allowed' in query
        ):
            return True
        pytest.fail(f'Unexpected query: {query}')

    tx = AsyncMock()
    tx.fetchval.side_effect = fetch
    meta = {
        'on': 'agent_executor://agent/execute',
        'agent_tool_grants': [
            {'toolId': A, 'binding': 'get_node_types', 'fromStep': True}
        ],
        'agent_package_digest': '0' * 64,
        'op_params': {
            'workload': 'repository-agent',
            'agent_id': str(agent),
            'task': 'Review',
        },
    }
    job = {'organization_id': org, 'data': {'metadata': meta}}
    await bind_agent_models(tx, [job], fabric_group_id='test-runtime')
    assert 'agent_tool_grants' not in meta
    assert meta['agent_package_digest'] == digest
    meta['op_params']['step_tool_ids'] = [A]
    with pytest.raises(ValueError, match='does not allow'):
        await bind_agent_models(tx, [job], fabric_group_id='test-runtime')


@pytest.mark.parametrize('tool', ['file_read', 'file_write', 'file_edit'])
def test_workspace_files_stay_in_the_invocation(tmp_path, monkeypatch, tool):
    from marie.agent.repository_tools import _call_workspace_tool

    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    target = tmp_path / 'outside.txt'
    target.write_text('original')
    (workspace / 'link').symlink_to(target)
    arguments = {
        'file_read': {},
        'file_write': {'content': 'changed'},
        'file_edit': {'old_text': 'original', 'new_text': 'changed'},
    }[tool]
    for path in ('../outside.txt', 'link', str(target), '~/outside.txt'):
        result = _call_workspace_tool(tool, {'path': path, **arguments})
        assert result.is_error and 'workspace' in result.content
    assert target.read_text() == 'original'


def test_workspace_shell_runs_only_one_utility(tmp_path, monkeypatch):
    from marie.agent.repository_tools import _call_workspace_tool

    monkeypatch.chdir(tmp_path)
    for command in ('ls ..', 'ls /', 'cat report.txt', 'sh'):
        assert _call_workspace_tool('shell', {'command': command}).is_error
    assert _call_workspace_tool('shell', {'command': 'pwd', 'timeout': 31}).is_error
    result = _call_workspace_tool('shell', {'command': 'echo hello > report.txt'})
    assert not result.is_error
    assert not (tmp_path / 'report.txt').exists()
