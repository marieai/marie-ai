from __future__ import annotations

from contextlib import nullcontext
from tempfile import TemporaryDirectory
from typing import Any, Optional, Union

import torch
from docarray import DocList
from marie.engine.llm_queue.config import llm_queue_enabled

from marie.api.docs import AssetKeyDoc
from marie.executor.extract.document_annotator_executor import DocumentAnnotatorExecutor
from marie.executor.extract.schema_annotation import SchemaAnnotation
from marie.extract.annotators.llm_annotator import LLMAnnotator
from marie.extract.registry.loader import initialize_components_from_config
from marie.logging_core.logger import MarieLogger
from marie.logging_core.predefined import default_logger as logger
from marie.runtime import requests


class DocumentAnnotatorLLMExecutor(DocumentAnnotatorExecutor):
    """Executor for document annotation"""

    def __init__(
        self,
        name: str = "",
        device: Optional[str] = None,
        num_worker_preprocess: int = 4,
        storage: dict[str, Any] = None,
        llm_tracking: dict[str, Any] = None,
        parsers: dict[str, Any] = None,
        dtype: Optional[Union[str, torch.dtype]] = None,
        **kwargs,
    ) -> None:

        kwargs['storage'] = storage
        kwargs['llm_tracking'] = llm_tracking
        super().__init__(**kwargs)
        self.logger = MarieLogger(
            getattr(self.metas, "name", self.__class__.__name__)
        ).logger
        queue_enabled = llm_queue_enabled()
        submission_mode = "queued-dispatch" if queue_enabled else "direct-batch"
        self.logger.info(
            f"LLM request submission mode: {submission_mode} "
            f"(LLM_QUEUE_ENABLED={str(queue_enabled).lower()})"
        )

        if parsers:
            result = initialize_components_from_config(parsers)
            logger.info(f"Loaded modules: {result['loaded']}")
            logger.info(f"Failed modules: {result['failed']}")
            logger.info(
                f"Total context providers: {result.get('total_context_providers', 0)}"
            )

        logger.info(f"Started executor : {self.__class__.__name__}")

    def deployment_status_details(self) -> dict[str, Any]:
        enabled = llm_queue_enabled()
        return {
            "llm_dispatch": {
                "enabled": enabled,
                "mode": "queued-dispatch" if enabled else "direct-batch",
            }
        }

    @requests(on='/annotator/llm', request_schema=DocList[AssetKeyDoc])
    async def annotator_llm(
        self, docs: DocList[AssetKeyDoc], parameters: dict, *args, **kwargs
    ) -> dict[str, Any]:
        """Run the configured LLM annotator with optional per-DAG schema output."""
        payload = (parameters or {}).get('payload') or {}
        params = payload.get('op_params') or {}
        schema_result = params.get('result_format') == 'schema'
        with (
            TemporaryDirectory(prefix='marie-schema-')
            if schema_result
            else nullcontext()
        ) as run_dir:
            schema = (
                SchemaAnnotation(parameters, self.root_config_dir, run_dir)
                if run_dir
                else None
            )
            return await self._process_annotation_request(
                docs, parameters, LLMAnnotator, *args, schema=schema, **kwargs
            )
