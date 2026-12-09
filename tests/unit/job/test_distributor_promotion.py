from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from marie.executor.kb.vector_store_executor import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    _run_param,
)
from marie.job.common import JobInfo, JobStatus
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.query_planner.base import QueryPlanRegistry
from marie.query_planner.kb_indexing_planner import PLAN_ID as KB_INDEXING_PLAN_ID
from marie.query_planner.kb_indexing_planner import query_planner_kb_indexing
from marie.scheduler.planner_util import query_plan_work_items
from marie.sensors.context import SensorEvaluationContext
from marie.sensors.daemon.worker import build_work_info
from marie.sensors.definitions.kb_document_sensor import KbDocumentSensor
from marie.sensors.types import SensorType


async def test_identity_keys_promoted_to_parameters() -> None:
    distributor = GatewayJobDistributor()
    metadata = {
        "uri": "s3://b/k",
        "ref_id": "k",
        "ref_type": "kb_document",
        "source_id": "s1",
        "index_name": "i1",
        "tenant_id": "t1",
        "run_params": {"multimodal": True},
    }
    # snapshot before _build_payload runs: parse_payload_to_docs mutates
    # `metadata` in place (e.g. pops "uri"), and job_info.metadata["metadata"]
    # is the same dict object, not a copy.
    expected = dict(metadata)
    job_info = JobInfo(
        status=JobStatus.PENDING,
        entrypoint="kb_indexing:///embed",
        metadata={"metadata": metadata},
    )

    parameters, _asset_doc = await distributor._build_payload("sub-1", job_info)

    for key in ("source_id", "index_name", "tenant_id", "ref_id", "ref_type", "uri"):
        assert parameters[key] == expected[key]


async def test_run_params_promoted_to_parameters() -> None:
    """run_params (chunk_size/chunk_overlap/segmentation_mode/multimodal) must
    reach the top level of `parameters`, not just parameters["payload"]["run_params"].
    """
    distributor = GatewayJobDistributor()
    metadata = {
        "uri": "s3://b/k",
        "ref_id": "k",
        "ref_type": "kb_document",
        "source_id": "s1",
        "index_name": "i1",
        "run_params": {
            "chunk_size": 256,
            "chunk_overlap": 32,
            "segmentation_mode": "character",
            "multimodal": True,
        },
    }
    job_info = JobInfo(
        status=JobStatus.PENDING,
        entrypoint="kb_indexing:///embed",
        metadata={"metadata": metadata},
    )

    parameters, _asset_doc = await distributor._build_payload("sub-1", job_info)

    assert parameters["run_params"] == {
        "chunk_size": 256,
        "chunk_overlap": 32,
        "segmentation_mode": "character",
        "multimodal": True,
    }
    # still reachable via the old nested location for anything reading the
    # full envelope directly
    assert parameters["payload"]["run_params"]["chunk_size"] == 256


async def test_kb_indexing_job_chunk_params_reach_embed_and_store_parameters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Carry a registered item's chunk settings from sensor admission to embedding."""
    monkeypatch.chdir(tmp_path)
    QueryPlanRegistry.register(KB_INDEXING_PLAN_ID, query_planner_kb_indexing)

    sensor = KbDocumentSensor({"id": "sid", "name": "kb-document-sensor"})
    pool = AsyncMock()
    pool.fetch.return_value = [
        {
            "tenant_id": "11111111-1111-4111-8111-111111111111",
            "index_id": "22222222-2222-4222-8222-222222222222",
            "source_id": "33333333-3333-4333-8333-333333333333",
            "item_id": "document",
            "indexing_dag_id": "44444444-4444-4444-8444-444444444444",
            "owner_type": "kb_document",
            "owner_id": "document",
            "uri": "s3://marie/report.pdf",
            "run_params": {
                "chunk_size": 512,
                "chunk_overlap": 64,
                "segmentation_mode": "character",
                "multimodal": True,
            },
        }
    ]
    context = SensorEvaluationContext(
        sensor_id="sid",
        sensor_name="kb-document-sensor",
        sensor_type=SensorType.DATA_SINK,
        resources={"postgres_pool": pool},
    )
    result = await sensor.evaluate(context)
    (run_request,) = result.run_requests

    root_work_info = build_work_info(
        run_request,
        sensor_id="sid",
        sensor_name="kb-document-sensor",
        job_name=run_request.job_name,
        dag_id=None,
    )

    _plan, dag_nodes = query_plan_work_items(root_work_info)
    embed_wi = next(wi for wi in dag_nodes if "EMBED" in wi.data["metadata"]["name"])

    job_metadata = embed_wi.data.copy()
    job_info = JobInfo(
        status=JobStatus.PENDING,
        entrypoint=embed_wi.data["metadata"]["on"],
        metadata=job_metadata,
    )

    distributor = GatewayJobDistributor()
    parameters, _asset_doc = await distributor._build_payload("sub-embed-1", job_info)

    assert _run_param(parameters, "chunk_size", DEFAULT_CHUNK_SIZE) == 512
    assert _run_param(parameters, "chunk_overlap", DEFAULT_CHUNK_OVERLAP) == 64
    assert _run_param(parameters, "segmentation_mode", None) == "character"
    assert _run_param(parameters, "multimodal", False) is True
    # identity fields still flow through unaffected by the run_params fix
    assert parameters["source_id"] == "33333333-3333-4333-8333-333333333333"
    assert parameters["index_name"] == "22222222-2222-4222-8222-222222222222"
