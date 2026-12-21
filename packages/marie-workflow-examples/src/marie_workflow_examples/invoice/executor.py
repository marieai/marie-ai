"""Scheduler endpoints for preparing and publishing an invoice note."""

from typing import Any

from docarray import DocList

from marie.api import AssetKeyDoc
from marie.executor.marie_executor import MarieExecutor
from marie.runtime import requests
from marie_workflow_examples.invoice.proposal import prepare, publish


class InvoiceProposalExecutor(MarieExecutor):
    """Prepare the note for review and publish the approved revision."""

    @requests(on='/invoice/propose')
    async def propose(
        self, docs: DocList[AssetKeyDoc], parameters: dict, **kwargs: Any
    ) -> dict[str, Any]:
        payload = parameters['payload']
        return {
            'job_output': prepare(
                payload['event_input'], organization=payload['organization_id']
            )
        }

    @requests(on='/invoice/publish')
    async def publish_note(
        self, docs: DocList[AssetKeyDoc], parameters: dict, **kwargs: Any
    ) -> dict[str, Any]:
        payload = parameters['payload']
        reviewed = payload['event_input']
        if reviewed['organization_id'] != payload['organization_id']:
            raise ValueError('Reviewed invoice belongs to a different organization')
        return {'job_output': publish(reviewed)}
