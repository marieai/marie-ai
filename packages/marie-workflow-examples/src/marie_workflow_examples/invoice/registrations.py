"""Render organization-owned sources, destinations and subscriptions for the normal event registry and rules API."""

import argparse
import json
from importlib.resources import files
from uuid import UUID

from marie.events.target_registry import _digest


def manifest(
    org: UUID, tenant: UUID | None, reviewer: UUID, queue: str, fabric: str
) -> dict:
    """Build the three bindings, named-node emission, and matching subscriptions."""
    plan = json.loads(files(__package__).joinpath('plan.json').read_text())
    submitted = f'urn:marie:tenant:{tenant}:invoice-submitted'
    if tenant is None:
        submitted = f'urn:example:invoice:{org}:submitted'
    proposed = f'urn:example:invoice:{tenant or org}:proposed'
    targets = {
        'invoice-producer': {
            'type': 'dag',
            'queue': queue,
            'fabric_group_id': fabric,
            'planner': 'invoice-proposal',
            'revision': 'v1',
            'plan_sha256': _digest(plan),
        },
        'invoice-review': {
            'type': 'human_review',
            'assigned_user_id': str(reviewer),
            'title': 'Review the proposed invoice note',
        },
        'invoice-publish': {
            'type': 'agent',
            'queue': queue,
            'fabric_group_id': fabric,
            'agent_ref': 'invoice-note@v1',
            'revision': 'v1',
            'approval_binding': 'invoice-review',
        },
    }
    output = (
        'tenant_id',
        'workspace_id',
        'document_id',
        'document_revision',
        'note',
        'proposal_sha256',
    )
    paths = {
        'job_id': '$.job_id',
        'dag_id': '$.dag_id',
        **{k: f'$.output.{k}' for k in output},
    }
    source = {
        'source': proposed,
        'type': 'example.invoice.proposed.v1',
        'queue': queue,
        'planner': 'invoice-proposal',
        'node': 'Prepare invoice note',
        'target_binding': 'invoice-producer',
        'input_paths': paths,
        'input_template': {key: f'<{key}>' for key in paths},
    }
    rules = []
    for target, origin, event_type in [
        ('invoice-producer', submitted, 'example.invoice.submitted.v1'),
        ('invoice-review', proposed, source['type']),
        (
            'invoice-publish',
            (
                f'urn:marie:review:{org}:{tenant}'
                if tenant
                else {'prefix': f'urn:marie:review:{org}'}
            ),
            'ai.marie.review.completed.v1',
        ),
    ]:
        pattern = {'source': [origin], 'type': [event_type]}
        if target == 'invoice-publish':
            pattern['data'] = {'decision': ['approve'], 'binding': ['invoice-review']}
        rules.append(
            {
                'name': target,
                'pattern': pattern,
                **({'tenant_filter': str(tenant)} if tenant else {}),
                'targets': [
                    {
                        'id': target,
                        'binding': target,
                        'type': targets[target]['type'],
                        'input_path': '$.data',
                    }
                ],
            }
        )
    return {
        'targets': targets,
        'source': source,
        'publisher': {'source': submitted},
        'rules': rules,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tenant', type=UUID, help='Limit this example to one tenant')
    for option in ('org', 'reviewer'):
        parser.add_argument('--' + option, type=UUID, required=True)
    parser.add_argument('--queue', required=True)
    parser.add_argument('--fabric', required=True)
    print(json.dumps(manifest(**vars(parser.parse_args())), indent=2))
