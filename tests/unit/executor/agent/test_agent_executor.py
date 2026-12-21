from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from docarray import DocList
from docarray.documents import TextDoc
from jsonschema import ValidationError

from marie.executor.agent import AgentExecutor
from tests.agent.reply_model import ReplyModel


def executor_with_reply(*replies: str | Exception) -> tuple[AgentExecutor, ReplyModel]:
    model = ReplyModel(*replies)
    return AgentExecutor(model=model), model


@pytest.mark.parametrize('payload', ['metadata', {'op_params': ['metadata']}])
async def test_local_task_with_documents_ignores_unrelated_payload(payload: object) -> None:
    executor, _ = executor_with_reply('processed')
    docs = DocList[TextDoc]([TextDoc(text='Review the record')])
    result = await executor.execute_endpoint(docs, parameters={'payload': payload})
    assert result[0].text == 'processed'


def test_agent_executor_only_uses_executor_namespace() -> None:
    import marie.agent

    assert not hasattr(marie.agent, "AgentExecutor")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("marie.agent.executor")
    assert AgentExecutor.__module__ == "marie.executor.agent.agent_executor"
    routes = AgentExecutor.requests_by_class["AgentExecutor"]
    assert "/agent/execute" in routes
    assert "/agent/run" not in routes


@pytest.mark.parametrize("option", ["agent_routes", "plugins", "plugin_daemon_addr"])
def test_retired_package_options_fail_at_startup(option: str) -> None:
    with pytest.raises(ValueError, match=option):
        AgentExecutor(**{option: None})


@pytest.mark.asyncio
async def test_chat_dispatches_through_registered_docarray_route() -> None:
    from marie.executor.agent.agent_executor import AgentResponseDoc

    executor, _ = executor_with_reply("Received")
    response = await executor.__acall__(
        "/chat",
        docs=DocList[TextDoc]([TextDoc(text="Hello")]),
        parameters={"conversation_id": "wire"},
        tracing_context=None,
    )
    assert response.doc_type is AgentResponseDoc
    assert response[0].text == "Received"
    assert response[0].tags["conversation_id"] == "wire"


@pytest.mark.asyncio
async def test_execute_is_stateless_and_validates_structured_output() -> None:
    executor, model = executor_with_reply('```json\n{"decision":"repair",}\n```')
    await executor._conversation_store.add_message(
        "run-1", {"role": "user", "content": [{"text": "ignored"}]}
    )

    result = await executor.execute_endpoint(
        DocList[TextDoc]([TextDoc(text="Review the finding")]),
        parameters={
            "execution_id": "run-1",
            "output_schema": {
                "type": "object",
                "properties": {"decision": {"const": "repair"}},
                "required": ["decision"],
                "additionalProperties": False,
            },
        },
    )

    assert json.loads(result[0].text) == {"decision": "repair"}
    messages = model.requests[0]
    assert "ignored" not in str(messages)
    assert messages[0]["content"][0]["text"] == "Review the finding"


@pytest.mark.asyncio
async def test_execute_preserves_multimodal_content_items() -> None:
    executor, model = executor_with_reply("done")

    await executor.execute_endpoint(
        DocList[TextDoc]([TextDoc(text="Review the current page")]),
        parameters={"content_items": [{"image": "data:image/png;base64,cGFnZQ=="}]},
    )

    message = model.requests[0][0]
    assert message["content"][0]["text"] == "Review the current page"
    assert message["content"][1]["image"]["source"]["bytes"] == b"page"


@pytest.mark.asyncio
async def test_execute_retries_invalid_structured_output() -> None:
    executor, model = executor_with_reply("[]", '{"decision":"repair"}')

    result = await executor.execute_endpoint(
        DocList[TextDoc]([TextDoc(text="Review")]),
        parameters={
            "output_schema": {
                "type": "object",
                "properties": {"decision": {"const": "repair"}},
                "required": ["decision"],
            }
        },
    )

    assert json.loads(result[0].text) == {"decision": "repair"}
    assert len(model.requests) == 2
    assert "did not satisfy" in model.requests[-1][-1]["content"][0]["text"]


@pytest.mark.asyncio
async def test_execute_rejects_invalid_structured_output() -> None:
    executor, _ = executor_with_reply('{"decision":"skip"}')

    with pytest.raises(ValidationError):
        await executor.execute_endpoint(
            DocList[TextDoc]([TextDoc(text="Review")]),
            parameters={
                "output_schema": {
                    "type": "object",
                    "properties": {"decision": {"const": "repair"}},
                    "required": ["decision"],
                }
            },
        )


@pytest.mark.asyncio
async def test_execute_raises_on_backend_failure() -> None:
    executor, _ = executor_with_reply(RuntimeError("model unavailable"))

    with pytest.raises(RuntimeError, match="model unavailable"):
        await executor.execute_endpoint(
            DocList[TextDoc]([TextDoc(text="Review")]),
        )


async def test_executor_uses_the_running_agents_model() -> None:
    with pytest.raises(ValueError, match="Move backend_config.model"):
        AgentExecutor(backend_config={"model": "fixed-worker-model"})

    executor = AgentExecutor(
        backend="openai",
        backend_config={
            "api_key": "test-key",
            "max_iterations": 4,
            "temperature": 0.0,
            "max_tokens": 4096,
            "timeout_seconds": 45,
            "base_url": "http://llm.test/v1",
        },
        system_message="Repair extraction findings.",
    )

    from strands import Agent
    from strands.models.openai import OpenAIModel

    with pytest.raises(ValueError, match="Studio AI Settings"):
        await executor._create_agent({})
    agent = await executor._create_agent({"payload": {"op_params": {"model": "qwen_v3_30b_instruct"}}})
    pool = AsyncMock()
    pool.fetchval.side_effect = [True, 'studio-default']
    executor.set_agent_model_catalog(AsyncMock(return_value=pool))
    fallback = await executor._create_agent({})
    assert fallback.model.get_config()["model_id"] == "studio-default"
    from marie.executor.agent.config import AgentConfig, LLMConfig

    configured = AgentExecutor.from_config(AgentConfig(llm=LLMConfig(model="agent-yaml", api_key="fixture")))
    inherited = {"payload": {"agent_model_source": "default", "op_params": {"model": "studio-default"}}}
    assert (await configured._create_agent(inherited)).model.get_config()["model_id"] == "agent-yaml"
    second = await executor._create_agent({"model": "second-agent-model"})
    assert second.model.get_config()["model_id"] == "second-agent-model"
    assert isinstance(agent, Agent)
    assert agent.system_prompt == "Repair extraction findings."
    assert executor._turn_limit({}) == {"turns": 4}
    model = agent.model
    assert isinstance(model, OpenAIModel)
    assert model.get_config()["model_id"] == "qwen_v3_30b_instruct"
    assert model.get_config()["params"] == {"temperature": 0.0, "max_tokens": 4096}
    assert model.client_args == {
        "api_key": "test-key",
        "base_url": "http://llm.test/v1",
        "timeout": 45,
        "max_retries": 0,
    }


@pytest.mark.asyncio
async def test_stream_failure_preserves_status_and_error_across_serialization() -> None:
    from marie.executor.agent.agent_executor import AgentResponseDoc

    executor, _ = executor_with_reply(RuntimeError("model unavailable"))
    docs = await executor.chat_stream_endpoint(
        DocList[TextDoc]([TextDoc(text="Review")])
    )
    restored = DocList[AgentResponseDoc].from_protobuf(docs.to_protobuf())
    assert restored[0].tags["status"] == "failed"
    assert restored[0].tags["error"] == "model unavailable"


@pytest.mark.asyncio
async def test_chat_records_native_turns_and_reuses_conversation_history() -> None:
    executor, model = executor_with_reply("first answer", "second answer")
    parameters = {"conversation_id": "shared"}
    await executor.chat_endpoint(
        DocList[TextDoc]([TextDoc(text="first")]), parameters=parameters
    )
    await executor.chat_stream_endpoint(
        DocList[TextDoc]([TextDoc(text="next")]), parameters=parameters
    )
    assert [m["content"][0]["text"] for m in model.requests[-1]] == [
        "first",
        "first answer",
        "next",
    ]
    stored = await executor._conversation_store.get_messages("shared")
    assert stored[-1] == {"role": "assistant", "content": [{"text": "second answer"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("image", ["/server/file.png", "https://example.test/page.png"])
async def test_media_requires_inline_data_before_model_invocation(image: str) -> None:
    executor, model = executor_with_reply("done")
    with pytest.raises(ValueError, match="base64 image data URI"):
        await executor.execute_endpoint(
            DocList[TextDoc]([TextDoc(text="Read")]),
            parameters={"content_items": [{"image": image}]},
        )
    assert not model.requests


def test_unsupported_backend_options_are_explicit() -> None:
    with pytest.raises(ValueError, match="tool_call_format"):
        AgentExecutor(backend_config={"tool_call_format": "hermes"})


def test_explicit_missing_config_file_is_an_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.yml"):
        AgentExecutor(config_path=str(tmp_path / "missing.yml"))


@pytest.mark.asyncio
async def test_tools_added_before_first_request_keep_configured_tools() -> None:
    from strands import tool

    @tool
    def configured() -> str:
        """Return configured tool output."""
        return "configured"

    @tool
    def added() -> str:
        """Return added tool output."""
        return "added"

    executor = AgentExecutor(tools=[configured])
    executor.add_tool(added)
    docs = await executor.list_tools_endpoint()
    assert {spec["name"] for spec in json.loads(docs[0].text)} == {
        "configured",
        "added",
    }


@pytest.mark.asyncio
async def test_conversation_scope_covers_turns_listing_and_clear() -> None:
    executor, model = executor_with_reply("reply")
    context = {
        "conversation_id": "shared",
        "organization_id": "org",
        "workspace_id": "ws",
        "user_id": "owner",
    }

    async def chat(text: str, params: dict) -> None:
        answer = await executor.chat_endpoint(
            DocList[TextDoc]([TextDoc(text=text)]), parameters=params
        )
        assert answer[0].tags["conversation_id"] == "shared"
        assert answer[0].tags["status"] == "completed"

    await chat("owner history", context)
    for field in ("organization_id", "workspace_id", "user_id"):
        other = {**context, field: "other"}
        listing = await executor.list_conversations_endpoint(parameters=other)
        assert json.loads(listing[0].text) == []
        await chat("independent", other)
        assert len(model.requests[-1]) == 1
        await executor.clear_conversation_endpoint(parameters=other)
    await chat("owner next", context)
    assert model.requests[-1][0]["content"][0]["text"] == "owner history"
    owned = await executor.list_conversations_endpoint(parameters=context)
    assert json.loads(owned[0].text)[0]["conversation_id"] == "shared"
    anonymous = await executor.list_conversations_endpoint()
    assert json.loads(anonymous[0].text) == []


@pytest.mark.asyncio
async def test_same_conversation_queues_turns_and_clear() -> None:
    import asyncio

    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingModel(ReplyModel):
        async def stream(self, messages, tool_specs, system_prompt, **kwargs):
            if messages[-1]["content"][0]["text"] == "first":
                started.set()
                await release.wait()
            async for event in super().stream(
                messages, tool_specs, system_prompt, **kwargs
            ):
                yield event

    model = BlockingModel("reply")
    executor = AgentExecutor(model=model)
    params = {"conversation_id": "shared"}

    def chat(text: str):
        return executor.chat_endpoint(
            DocList[TextDoc]([TextDoc(text=text)]), parameters=params
        )

    first = asyncio.create_task(chat("first"))
    await asyncio.wait_for(started.wait(), 2)
    second = asyncio.create_task(chat("second"))
    await asyncio.sleep(0)
    cleared = asyncio.create_task(
        executor.clear_conversation_endpoint(parameters=params)
    )
    await asyncio.sleep(0)
    assert not second.done() and not cleared.done()
    release.set()
    await asyncio.wait_for(asyncio.gather(first, second, cleared), 3)
    assert [item["content"][0]["text"] for item in model.requests[-1]] == [
        "first",
        "reply",
        "second",
    ]
    assert await executor._conversation_store.get_messages("shared") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_executor_asks_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approved: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "review.txt"
    prompts = []

    async def review(prompt: str) -> bool:
        assert not path.exists()
        prompts.append(prompt)
        return approved

    model = ReplyModel(
        {"name": "file_write", "input": {"path": path.name, "content": "Reviewed"}},
        "Finished",
    )
    with AgentExecutor(model=model, tools=["file_write"], review_tool_call=review) as executor:
        await executor.execute_endpoint(DocList[TextDoc]([TextDoc(text="Save the review")]))
    assert len(prompts) == 1 and path.name in prompts[0]
    assert len(model.requests) == 2
    tool_result = model.requests[-1][-1]["content"][0]["toolResult"]
    assert tool_result["status"] == ("success" if approved else "error")
    if approved:
        assert path.read_text() == "Reviewed"
    else:
        assert not path.exists()


@pytest.mark.parametrize('pool_failure', [False, True])
async def test_executor_async_close_always_awaits_base_shutdown(
    monkeypatch, pool_failure
):
    from marie.executor.agent import AgentExecutor
    from marie.executor.marie_executor import MarieExecutor

    executor = AgentExecutor()
    pool_close = AsyncMock(
        side_effect=RuntimeError('close failed') if pool_failure else None
    )
    executor._isolated_execution = SimpleNamespace(aclose=pool_close)
    base_close = AsyncMock()
    monkeypatch.setattr(MarieExecutor, 'aclose', base_close)
    if pool_failure:
        with pytest.raises(RuntimeError, match='close failed'):
            await executor.aclose()
    else:
        await executor.aclose()
    pool_close.assert_awaited_once()
    base_close.assert_awaited_once()
