from typing import Any

from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.hitl.base_hitl_executor import BaseHitlExecutor
from marie.runtime import requests


class HitlApprovalExecutor(BaseHitlExecutor):
    @requests(on=["/hitl/approval", "/default"], response_schema=DocList[TextDoc])
    async def approval(
        self, docs: DocList[TextDoc], parameters: dict[str, Any], **kwargs
    ):
        """Execute the scheduled approval gate in the assigned Studio review queue."""
        return await self.review(parameters, "HITL_APPROVAL")
