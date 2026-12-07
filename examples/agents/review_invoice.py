"""Read a frozen invoice proposal and submit a human decision over HTTPS."""

from __future__ import annotations

import argparse
import json
import os
import sys
from getpass import getpass
from uuid import UUID, uuid4

import httpx


def review(client: httpx.Client, review_id: str, idempotency_key: str) -> None:
    """Display the stored proposal as escaped text before asking for a decision."""
    path = f'/api/agent-reviews/{review_id}'
    response = client.get(path)
    response.raise_for_status()
    proposal = response.json()
    # Escape terminal control sequences and bidirectional text inside invoice content.
    print(json.dumps(proposal, ensure_ascii=True, indent=2))
    if proposal['decision'] is not None:
        return

    print(
        'Approval authorizes publication of this exact note to the displayed destination. '
        'Denial authorizes no publication. Removing your reviewer role ends your access. '
        'Revoking tenant or document access before publication cancels the job.'
    )
    choice = input('Enter approve or deny, or press Return to leave pending: ').strip()
    if not choice:
        return
    if choice not in ('approve', 'deny'):
        raise ValueError('Enter approve or deny to record a decision')
    print(f'Idempotency key for this decision: {idempotency_key}', flush=True)
    result = client.post(
        path + '/decision',
        json={
            'decision': choice,
            'proposal_digest': proposal['proposal_digest'],
            'idempotency_key': idempotency_key,
        },
    )
    result.raise_for_status()
    print(json.dumps(result.json(), ensure_ascii=True, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gateway', help='HTTPS gateway URL')
    parser.add_argument('review_id', type=UUID)
    parser.add_argument(
        '--idempotency-key', type=UUID, help='Key printed on a previous attempt'
    )
    args = parser.parse_args()
    try:
        url = httpx.URL(args.gateway)
    except httpx.InvalidURL:
        parser.error('Invalid gateway URL')
    if (
        url.scheme != 'https'
        or not url.host
        or url.userinfo
        or url.query
        or url.fragment
    ):
        parser.error('Use an HTTPS gateway URL without credentials, query or fragment')
    token = os.environ.get('MARIE_REVIEWER_TOKEN') or getpass('Reviewer access token: ')
    if not token.strip():
        parser.error('A reviewer access token is required')
    try:
        with httpx.Client(
            base_url=url,
            headers={'Authorization': f'Bearer {token}'},
            follow_redirects=False,
        ) as client:
            review(client, str(args.review_id), str(args.idempotency_key or uuid4()))
    except httpx.HTTPStatusError as error:
        print(
            f'Review request failed (HTTP {error.response.status_code})',
            file=sys.stderr,
        )
        return 1
    except httpx.RequestError:
        print(
            'Gateway connection failed. Use the same idempotency key to retry.',
            file=sys.stderr,
        )
        return 1
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
