import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from marie.serve.stream import RequestStreamer


def test_parallel_branch_without_endpoint_preserves_matching_schema() -> None:
    missing = {"input": None, "output": None}
    match = {"input": str, "output": int}
    graph = SimpleNamespace(
        _get_all_endpoints=AsyncMock(return_value=["/execute", "/absent"]),
        origin_nodes=[
            SimpleNamespace(
                _get_leaf_input_output_model=Mock(side_effect=[[missing, match], []])
            ),
            SimpleNamespace(
                _get_leaf_input_output_model=Mock(return_value=[missing])
            ),
        ],
    )
    streamer = RequestStreamer(Mock(), Mock(), logger=Mock())
    schemas = asyncio.run(
        streamer._get_endpoints_input_output_models(graph, Mock(), None)
    )
    assert schemas == {"/execute": match}
