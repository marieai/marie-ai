import json
from pathlib import Path
from uuid import uuid4

import pytest

from deploy.marie_sandbox.protocol import invocation, output_format, wire_limit
from deploy.marie_sandbox.workload_contract import (
    WorkloadContract,
    contract_for,
    installed_contracts,
)
from marie.executor.agent import AGENT_ENDPOINT
from marie.executor.agent.sandbox_contracts import AttemptDeployment, resolve_binding


def test_agent_executor_has_no_invoice_implementation_dependencies() -> None:
    root = Path(__file__).resolve().parents[4] / 'marie/executor/agent'
    assert root.is_dir()
    assert not [
        str(p.relative_to(root))
        for p in root.rglob('*.py')
        if 'invoice' in p.read_text().lower()
    ]


def test_installed_profile_owns_review_policy_and_input_budget(tmp_path: Path) -> None:
    deployment = {
        'runtime': {
            'provider': 'self_hosted',
            'profile': 'demo',
            'profile_digest': 'a' * 64,
        },
        'image_digest': 'b' * 64,
        'bindings': [
            {
                'contract': 'application',
                'workload': 'invoice',
                'policy': 'box',
                'profile_digest': 'c' * 64,
            }
        ],
        'max_input_bytes': 50 << 20,
        'max_output_bytes': 2 << 20,
        'input_roots': {'invoice': tmp_path},
    }
    validated = AttemptDeployment.model_validate(deployment)
    binding = resolve_binding(
        validated, AGENT_ENDPOINT, 'invoice', organization_id=uuid4()
    )
    assert (
        binding.max_input_bytes == contract_for('invoice').max_input_bytes == 12 << 20
    )
    assert binding.target.result_format == 'json'
    old = {k: v for k, v in deployment.items() if k != 'input_roots'}
    assert (
        AttemptDeployment.model_validate({**old, 'invoice_input_root': tmp_path})
        == validated
    )
    with pytest.raises(ValueError):
        AttemptDeployment.model_validate(old)
    with pytest.raises(ValueError):
        AttemptDeployment.model_validate(
            {
                **deployment,
                'bindings': [{**deployment['bindings'][0], 'output_format': 'text'}],
            }
        )


def test_structured_wire_format_follows_the_installed_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A profile with another name and payload field exercises the normal guest decoder.
    name = 'quality-check'
    contract = WorkloadContract(
        required_output='json', max_input_bytes=320, payload_field='inspection'
    )
    monkeypatch.setitem(installed_contracts(), name, contract)
    payload = dict(
        workload=name, task='Inspect', system_message='Start', inspection={'count': 3}
    )
    encoded = json.dumps(payload).encode()
    binding = {
        'target': {'contract': 'application', 'workload': name},
        'max_input_bytes': 1024,
    }
    assert output_format(name, None) == 'json'
    assert wire_limit(binding, 'input') == 320
    assert invocation(encoded, workload=name, max_input_bytes=len(encoded)) == payload
    with pytest.raises(ValueError, match='Oversized'):
        invocation(encoded, workload=name, max_input_bytes=len(encoded) - 1)
    with pytest.raises(ValueError):
        invocation(json.dumps({**payload, 'model': 'other'}).encode(), workload=name)
    with pytest.raises(ValueError):
        invocation(encoded, workload='unconfigured')
