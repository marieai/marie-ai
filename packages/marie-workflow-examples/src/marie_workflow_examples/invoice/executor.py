"""Ordinary scheduler endpoint for the invoice proposal node."""

from typing import Any

from docarray import DocList

from marie.api import AssetKeyDoc
from marie.executor.marie_executor import MarieExecutor
from marie.runtime import requests
from marie_workflow_examples.invoice.proposal import prepare


class InvoiceProposalExecutor(MarieExecutor):
    """Prepare the public fields for the assigned Studio reviewer."""

    @requests(on='/invoice/propose')
    async def propose(
        self, docs: DocList[AssetKeyDoc], parameters: dict, **kwargs: Any
    ):
        payload = parameters['payload']
        return {
            'job_output': prepare(
                payload['event_input'],
                tenant=payload['tenant_id'],
                workspace=payload.get('workspace_id'),
            )
        }
