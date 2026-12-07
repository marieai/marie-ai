"""Verify native Strands memory retrieval and persistence with scoped Mem0 calls."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from docarray import DocList
from docarray.documents import TextDoc
from marie.agent.memory import Mem0Store
from strands import Agent
from strands.memory import MemoryManager

from marie.executor.agent import AgentExecutor
from tests.agent.reply_model import ReplyModel


@pytest.mark.asyncio
async def test_scoped_memory_is_injected_and_new_exchange_is_saved() -> None:
    client = AsyncMock()
    client.search.return_value = {
        "results": [{"memory": "The customer prefers euros."}]
    }
    stores = [
        Mem0Store(client, tenant_id=tenant, user_id="alice", agent_id="invoices")
        for tenant in ("north", "south")
    ]
    for store in stores:
        model = ReplyModel("The price is €8.")
        manager = MemoryManager(stores=[store], search_tool_config=False)
        agent = Agent(model=model, memory_manager=manager, callback_handler=None)
        await agent.invoke_async("How much?")
        await manager.flush()
        assert "The customer prefers euros." in str(model.requests[0])
        assert "The customer prefers euros." not in str(agent.messages)

    assert client.search.await_count == client.add.await_count == 2
    for search, add, tenant in zip(
        client.search.await_args_list, client.add.await_args_list, ("north", "south")
    ):
        scope = {"user_id": f'["{tenant}","alice"]', "agent_id": "invoices"}
        assert search.kwargs["filters"] == scope
        assert add.kwargs == scope
        assert add.args[0] == [
            {"role": "user", "content": "How much?"},
            {"role": "assistant", "content": "The price is €8."},
        ]


@pytest.mark.parametrize("tenant,user", [("", "alice"), ("north", ""), ("north", " ")])
def test_mem0_rejects_missing_identity(tenant: str, user: str) -> None:
    with pytest.raises(ValueError):
        Mem0Store(AsyncMock(), tenant_id=tenant, user_id=user)


@pytest.mark.asyncio
async def test_configured_executor_persists_under_request_identity(tmp_path) -> None:
    config = tmp_path / "agent.yml"
    config.write_text(
        "name: finance\nmem0:\n  enabled: true\n"
        "guardrails:\n  after:\n    - type: pii\n"
    )
    client = AsyncMock()
    client.search.return_value = {"results": []}
    factory = Mock(return_value=client)
    mem0 = SimpleNamespace(AsyncMemory=SimpleNamespace(from_config=factory))
    model = ReplyModel("Contact billing@example.com.")
    with patch.dict("sys.modules", {"mem0": mem0}):
        executor = AgentExecutor(config_path=str(config), model=model)
        result = await executor.execute_endpoint(
            DocList[TextDoc]([TextDoc(text="What is the total?")]),
            parameters={"organization_id": "acme", "user_id": "alex"},
        )
    assert result[0].text == "Contact [EMAIL REDACTED]."
    factory.assert_called_once()
    assert client.search.await_args.kwargs["filters"] == {
        "user_id": '["acme","alex"]',
        "agent_id": "finance",
    }
    assert client.add.await_args.args[0][-1] == {
        "role": "assistant", "content": result[0].text,
    }
    assert client.add.await_args.kwargs["user_id"] == '["acme","alex"]'
