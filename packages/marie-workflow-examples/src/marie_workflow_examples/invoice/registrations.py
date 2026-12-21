"""Render organization-owned sources, destinations and subscriptions for the normal event registry and rules API."""

import argparse
import json
from importlib.resources import files
from uuid import UUID

from marie.events.target_registry import _digest


def manifest(org: UUID, reviewer: UUID, queue: str, fabric: str) -> dict:
    """Build the invoice workflow's destinations, emissions, and subscriptions."""
    plan = json.loads(files(__package__).joinpath('plan.json').read_text())
    publication = json.loads(
        files(__package__).joinpath('publication-plan.json').read_text()
    )
    submitted = f'urn:marie:organization:{org}:invoice-submitted'
    proposed = f'urn:example:invoice:{org}:proposed'
    published = f'urn:example:invoice:{org}:published'
    review_source = f'urn:marie:review:{org}'
    review_type = 'ai.marie.review.completed.v1'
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
            'type': 'dag',
            'queue': queue,
            'fabric_group_id': fabric,
            'planner': 'invoice-publication',
            'plan_sha256': _digest(publication),
            'revision': 'v1',
            'approval_binding': 'invoice-review',
        },
        'invoice-results': {'type': 'log'},
    }
    output = (
        'organization_id',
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
    publication_source = {
        'source': published,
        'type': 'example.invoice.published.v1',
        'queue': queue,
        'planner': 'invoice-publication',
        'node': 'Publish approved invoice note',
        'target_binding': 'invoice-publish',
        'input_path': '$.output',
    }
    review = {'source': [review_source], 'type': [review_type]}
    patterns = {
        'invoice-producer': {
            'source': [submitted],
            'type': ['example.invoice.submitted.v1'],
        },
        'invoice-review': {'source': [proposed], 'type': [source['type']]},
        'invoice-publish': {
            **review,
            'data': {'binding': ['invoice-review'], 'decision': ['approve']},
        },
        'invoice-results': {
            '$or': [
                {
                    **review,
                    'data': {
                        'binding': ['invoice-review'],
                        'decision': ['approve', 'reject'],
                    },
                },
                {'source': [published], 'type': [publication_source['type']]},
            ]
        },
    }
    rules = [
        {
            'name': target,
            'pattern': pattern,
            'targets': [
                {
                    'id': target,
                    'binding': target,
                    'type': targets[target]['type'],
                    'input_path': '$.data',
                }
            ],
        }
        for target, pattern in patterns.items()
    ]
    return {
        'targets': targets,
        'source': source,
        'publication_source': publication_source,
        'publisher': {'source': submitted},
        'rules': rules,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('org', 'reviewer'):
        parser.add_argument('--' + option, type=UUID, required=True)
    parser.add_argument('--queue', required=True)
    parser.add_argument('--fabric', required=True)
    print(json.dumps(manifest(**vars(parser.parse_args())), indent=2))
