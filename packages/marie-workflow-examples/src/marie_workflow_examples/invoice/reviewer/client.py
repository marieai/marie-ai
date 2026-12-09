"""HTTP calls made by the external invoice application."""

from __future__ import annotations

import json
from urllib.parse import urlsplit
from uuid import UUID, uuid5

import httpx

from marie_workflow_examples.invoice.proposal import prepare


def service_url(url: str) -> str:
    """Validate the configured origin before sending a credential."""
    parsed = urlsplit(url)
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ('', '/')
        or parsed.query
        or parsed.fragment
        or not (
            parsed.scheme == 'https'
            or parsed.scheme == 'http'
            and parsed.hostname in ('127.0.0.1', 'localhost', '::1')
        )
    ):
        raise ValueError('Use an HTTPS service origin, or HTTP on loopback.')
    return url.rstrip('/')


class ReviewerClient:
    """Call the public gateway and the assigned reviewer's HITL endpoints."""

    def __init__(
        self,
        gateway: httpx.AsyncClient,
        studio: httpx.AsyncClient,
        organization: UUID,
        key: str,
        results_rule_id: UUID,
    ) -> None:
        self.gateway = gateway
        self.studio = studio
        self.organization = organization
        self.key = key
        self.results_rule_id = results_rule_id

    async def close(self) -> None:
        await self.gateway.aclose()
        await self.studio.aclose()

    async def submit(self, invoice: dict) -> dict:
        """Publish an invoice submission under the configured organization."""
        if set(invoice) != {
            'document_id',
            'document_revision',
            'invoice_number',
            'currency',
            'total_minor_units',
        }:
            raise ValueError(
                'Expected document ID, revision, invoice number, currency, and total in minor units.'
            )
        prepare(invoice, organization=str(self.organization))
        source = f'urn:marie:organization:{self.organization}:invoice-submitted'
        event_id = uuid5(
            self.organization,
            f"{invoice['document_id']}/{invoice['document_revision']}",
        )
        response = await self.gateway.post(
            '/api/events/put',
            headers={
                'Authorization': f'Bearer {self.key}',
                'Content-Type': 'application/cloudevents+json',
            },
            json={
                'specversion': '1.0',
                'source': source,
                'id': str(event_id),
                'type': 'example.invoice.submitted.v1',
                'datacontenttype': 'application/json',
                'data': invoice,
            },
        )
        response.raise_for_status()
        return response.json()

    async def _review_outcomes(self) -> dict[str, dict]:
        response = await self.gateway.get(
            f'/api/events/rules/{self.results_rule_id}/deliveries',
            params={'limit': 100},
            headers={'Authorization': f'Bearer {self.key}'},
        )
        response.raise_for_status()
        decisions: dict[str, dict] = {}
        review_source = f'urn:marie:review:{self.organization}'
        for delivery in response.json():
            event = delivery['event']
            data = event.get('data')
            if not isinstance(data, dict):
                continue
            if (
                event['source'] == review_source
                and event['type'] == 'ai.marie.review.completed.v1'
                and data.get('binding') == 'invoice-review'
                and data.get('review_id') == event['id']
                and data.get('decision') in ('approve', 'reject')
            ):
                decisions.setdefault(event['id'], {})['decision'] = data['decision']
            elif (
                event['source'] == f'urn:example:invoice:{self.organization}:published'
                and event['type'] == 'example.invoice.published.v1'
                and event.get('causationsource') == review_source
                and event.get('causationid')
                and data.get('publication_id')
            ):
                decisions.setdefault(event['causationid'], {})['publication_id'] = data[
                    'publication_id'
                ]
        return decisions

    async def _query(self, procedure: str, **params: object) -> dict:
        response = await self.studio.get(
            f'/api/trpc/hitl.{procedure}',
            params={
                'input': json.dumps(
                    {'json': {'organizationId': str(self.organization), **params}}
                )
            },
        )
        response.raise_for_status()
        return response.json()['result']['data']['json']

    def _invoice(self, request: dict) -> dict | None:
        context = request.get('contextData') or {}
        if not isinstance(context, dict) or (
            request['requestType'] != 'approval'
            or context.get('source')
            != f'urn:example:invoice:{self.organization}:proposed'
            or context.get('organization_id') != str(self.organization)
            or context.get('delivery_id') != request['id']
        ):
            return None
        proposal = request['requestPayload']
        review = {
            'id': request['id'],
            'title': request['title'],
            'status': request['status'],
            'note': proposal['note'],
            'document_id': proposal['document_id'],
            'document_revision': proposal['document_revision'],
        }
        decision = (request.get('responseData') or {}).get('decision')
        if review['status'] == 'completed' and decision in ('approve', 'reject'):
            review['decision'] = decision
        return review

    async def list_reviews(self) -> list[dict]:
        """Show assigned invoice reviews with receipts from the results subscription."""
        page = await self._query('listMyRequests', status='all', limit=100, offset=0)
        assigned = {row['id']: row for row in page['requests']}
        if page['total'] > len(assigned):
            # History is recent, but an older open invoice must still be actionable.
            for status in ('pending', 'in_review'):
                offset = 0
                while True:
                    open_page = await self._query(
                        'listMyRequests', status=status, limit=100, offset=offset
                    )
                    rows = open_page['requests']
                    assigned.update((row['id'], row) for row in rows)
                    offset += len(rows)
                    if not rows or offset >= open_page['total']:
                        break
        reviews = [
            invoice for row in assigned.values() if (invoice := self._invoice(row))
        ]
        if reviews:
            outcomes = await self._review_outcomes()
            for review in reviews:
                review.update(outcomes.get(review['id'], {}))
        return reviews

    async def decide(self, review_id: UUID, decision: str) -> dict:
        """Vote on the reviewed snapshot using the signed, request-specific waitpoint."""
        request = await self._query('getRequest', requestId=str(review_id))
        if self._invoice(request) is None:
            raise LookupError('Invoice review not found.')
        manifest = await self._query('getWaitpoint', requestId=str(review_id))
        response = await self.studio.post(
            f'/api/hitl/waitpoints/{review_id}/complete',
            headers={'Authorization': 'Bearer ' + manifest['publicAccessToken']},
            json={'decision': decision},
        )
        response.raise_for_status()
        return {'status': response.json()['status']}
