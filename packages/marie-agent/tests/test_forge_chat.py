"""Exercise the actual Strands loop without a provider or a database."""

from typing import Any

import pytest
from marie.agent.forge_chat import create_agent, run_turn
from strands.types.exceptions import EventLoopException


async def test_strands_dispatches_both_calls_before_synthesis() -> None:
    replies = iter([["first", "second"], ["third"], []])
    requests = []

    def studio(request: dict[str, Any]) -> dict[str, Any]:
        requests.append(request)
        if request["op"] == "model":
            return {"calls": next(replies)}
        return {"accepted": True}

    with create_agent(studio) as agent:
        await run_turn(agent)
    assert requests == [
        {"op": "model"},
        {"op": "search", "handle": "first"},
        {"op": "search", "handle": "second"},
        {"op": "model"},
        {"op": "search", "handle": "third"},
        {"op": "model"},
    ]


async def test_denied_search_never_requests_another_model_call() -> None:
    calls = []

    def studio(request: dict[str, Any]) -> dict[str, Any]:
        calls.append(request["op"])
        return {"calls": ["denied"], "accepted": False}

    with (
        create_agent(studio) as agent,
        pytest.raises(EventLoopException, match="Studio kb_search_selected failed"),
    ):
        await run_turn(agent)
    assert calls == ["model", "search"]


async def test_studio_batch_uses_one_opaque_handle_per_model_round() -> None:
    requests: list[dict[str, Any]] = []
    replies = iter([["batch-one"], ["batch-two"], []])

    def exchange(request: dict[str, Any]) -> dict[str, Any]:
        requests.append(request)
        if request["op"] == "model":
            return {"calls": next(replies)}
        return {"accepted": True}

    with create_agent(exchange, batch=True) as agent:
        await run_turn(agent)
    assert requests == [
        {"op": "model"},
        {"op": "batch", "handle": "batch-one"},
        {"op": "model"},
        {"op": "batch", "handle": "batch-two"},
        {"op": "model"},
    ]
