"""Tests for DocumentSearchTool and MultiDocumentSearchTool."""

import json
from dataclasses import dataclass
from typing import List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest
from marie.agent.tools import ToolOutput

from marie.rag.agent_document_search import (
    DocumentSearchInput,
    DocumentSearchTool,
    MultiDocumentSearchTool,
)


@dataclass
class MockSource:
    """Mock source for testing."""

    filename: str
    page: Optional[int] = None
    similarity: float = 0.85

    def model_dump(self):
        return {
            "filename": self.filename,
            "page": self.page,
            "similarity": self.similarity,
        }


@dataclass
class MockRetrievalResult:
    """Mock retrieval result."""

    nodes: List[dict]
    sources: List[MockSource]
    query: str
    rephrased_query: Optional[str] = None


class MockRetriever:
    """Mock RAGRetriever for testing."""

    def __init__(self, results: Optional[MockRetrievalResult] = None):
        self._results = results or MockRetrievalResult(
            nodes=[{"content": "Test content"}],
            sources=[MockSource(filename="test.pdf", page=1)],
            query="test query",
        )
        self.aretrieve = AsyncMock(return_value=self._results)


class TestDocumentSearchToolMetadata:
    """Tests for DocumentSearchTool metadata."""

    def test_default_name(self):
        """Tool should have default name 'document_search'."""
        retriever = MockRetriever()
        tool = DocumentSearchTool(retriever=retriever)
        assert tool.name == "document_search"

    def test_custom_name(self):
        """Tool should accept custom name."""
        retriever = MockRetriever()
        tool = DocumentSearchTool(retriever=retriever, name="my_search")
        assert tool.name == "my_search"

    def test_default_description(self):
        """Tool should have default description."""
        retriever = MockRetriever()
        tool = DocumentSearchTool(retriever=retriever)
        assert "Search through uploaded documents" in tool.description

    def test_custom_description(self):
        """Tool should accept custom description."""
        retriever = MockRetriever()
        tool = DocumentSearchTool(
            retriever=retriever, description="Custom search description"
        )
        assert tool.description == "Custom search description"

    def test_input_schema(self):
        """Tool should have DocumentSearchInput schema."""
        retriever = MockRetriever()
        tool = DocumentSearchTool(retriever=retriever)
        assert tool.metadata.fn_schema is DocumentSearchInput


class TestDocumentSearchToolAcall:
    """Tests for DocumentSearchTool async execution."""

    @pytest.mark.asyncio
    async def test_basic_search(self):
        """acall should return search results."""
        result = MockRetrievalResult(
            nodes=[{"content": "Authentication uses JWT tokens."}],
            sources=[MockSource(filename="api_docs.pdf", page=5, similarity=0.92)],
            query="authentication",
        )
        retriever = MockRetriever(result)
        tool = DocumentSearchTool(retriever=retriever)

        output = await tool.acall(query="authentication")

        assert isinstance(output, ToolOutput)
        assert output.is_error is False
        assert "api_docs.pdf" in output.content
        assert "JWT tokens" in output.content
        retriever.aretrieve.assert_called_once()

    @pytest.mark.asyncio
    async def test_search_with_source_filter(self):
        """acall should pass source_ids to retriever."""
        retriever = MockRetriever()
        tool = DocumentSearchTool(retriever=retriever)

        await tool.acall(query="test", source_ids=["doc1", "doc2"])

        retriever.aretrieve.assert_called_once()
        call_kwargs = retriever.aretrieve.call_args.kwargs
        assert call_kwargs["source_ids"] == ["doc1", "doc2"]

    @pytest.mark.asyncio
    async def test_search_with_available_sources(self):
        """acall should use available_sources when source_ids not provided."""
        retriever = MockRetriever()
        tool = DocumentSearchTool(
            retriever=retriever, available_sources=["api_docs", "user_guide"]
        )

        await tool.acall(query="test")

        call_kwargs = retriever.aretrieve.call_args.kwargs
        assert call_kwargs["source_ids"] == ["api_docs", "user_guide"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("available", "requested", "expected"),
        [
            (["one", "two"], ["other", "two"], ["two"]),
            (["one"], ["other"], []),
            (["one"], [], []),
            ([], None, []),
            ([], ["other"], []),
            (None, [], []),
        ],
    )
    async def test_search_stays_within_source_scope(
        self, available, requested, expected
    ):
        retriever = MockRetriever()
        tool = DocumentSearchTool(retriever, available_sources=available)

        result = await tool.safe_acall({"query": "test", "source_ids": requested})

        assert result.raw_input["source_ids"] == expected
        if expected:
            retriever.aretrieve.assert_awaited_once_with(
                query="test", source_ids=expected, top_k=5
            )
        else:
            retriever.aretrieve.assert_not_awaited()
            assert result.raw_output["sources"] == []
            assert result.raw_output["nodes"] == []

    @pytest.mark.asyncio
    async def test_search_with_top_k(self):
        """acall should pass top_k to retriever."""
        retriever = MockRetriever()
        tool = DocumentSearchTool(retriever=retriever)

        await tool.acall(query="test", top_k=10)

        call_kwargs = retriever.aretrieve.call_args.kwargs
        assert call_kwargs["top_k"] == 10

    @pytest.mark.asyncio
    async def test_search_no_results(self):
        """acall should handle no results gracefully."""
        result = MockRetrievalResult(nodes=[], sources=[], query="nothing")
        retriever = MockRetriever(result)
        tool = DocumentSearchTool(retriever=retriever)

        output = await tool.acall(query="nothing")

        assert output.is_error is False
        assert "No relevant documents found" in output.content

    @pytest.mark.asyncio
    async def test_search_error_handling(self):
        """acall should handle retriever errors."""
        retriever = MockRetriever()
        retriever.aretrieve = AsyncMock(side_effect=Exception("Connection failed"))
        tool = DocumentSearchTool(retriever=retriever)

        output = await tool.acall(query="test")

        assert output.is_error is True
        assert "failed" in output.content.lower()

    @pytest.mark.asyncio
    async def test_raw_output_structure(self):
        """acall should include structured raw_output."""
        result = MockRetrievalResult(
            nodes=[{"content": "Test"}],
            sources=[MockSource(filename="test.pdf")],
            query="test",
            rephrased_query="expanded test query",
        )
        retriever = MockRetriever(result)
        tool = DocumentSearchTool(retriever=retriever)

        output = await tool.acall(query="test")

        assert "nodes" in output.raw_output
        assert "sources" in output.raw_output
        assert "query" in output.raw_output


class TestDocumentSearchToolFormatting:
    """Tests for result formatting."""

    @pytest.mark.asyncio
    async def test_format_with_page_number(self):
        """Results should include page numbers when available."""
        result = MockRetrievalResult(
            nodes=[{"content": "Page content"}],
            sources=[MockSource(filename="doc.pdf", page=42)],
            query="test",
        )
        retriever = MockRetriever(result)
        tool = DocumentSearchTool(retriever=retriever)

        output = await tool.acall(query="test")

        assert "p.42" in output.content

    @pytest.mark.asyncio
    async def test_format_without_page_number(self):
        """Results should work without page numbers."""
        result = MockRetrievalResult(
            nodes=[{"content": "Content"}],
            sources=[MockSource(filename="doc.pdf", page=None)],
            query="test",
        )
        retriever = MockRetriever(result)
        tool = DocumentSearchTool(retriever=retriever)

        output = await tool.acall(query="test")

        assert "[doc.pdf]" in output.content
        assert "p." not in output.content

    @pytest.mark.asyncio
    async def test_format_truncates_long_content(self):
        """Very long content should be truncated."""
        long_content = "A" * 2000
        result = MockRetrievalResult(
            nodes=[{"content": long_content}],
            sources=[MockSource(filename="doc.pdf")],
            query="test",
        )
        retriever = MockRetriever(result)
        tool = DocumentSearchTool(retriever=retriever)

        output = await tool.acall(query="test")

        assert "..." in output.content
        assert len(output.content) < len(long_content) + 200


class TestMultiDocumentSearchToolMetadata:
    """Tests for MultiDocumentSearchTool metadata."""

    def test_default_name(self):
        """Tool should have default name."""
        retriever = MockRetriever()
        tool = MultiDocumentSearchTool(
            retriever=retriever,
            source_configs={"api": {"source_ids": ["s1"]}},
        )
        assert tool.name == "multi_document_search"

    def test_description_includes_collections(self):
        """Description should list available collections."""
        retriever = MockRetriever()
        tool = MultiDocumentSearchTool(
            retriever=retriever,
            source_configs={
                "api_docs": {"source_ids": ["s1"]},
                "user_guide": {"source_ids": ["s2"]},
            },
        )
        assert "api_docs" in tool.description
        assert "user_guide" in tool.description


class TestMultiDocumentSearchToolAcall:
    """Tests for MultiDocumentSearchTool async execution."""

    @pytest.mark.asyncio
    async def test_search_all_collections(self):
        """acall should search all collections by default."""
        retriever = MockRetriever()
        tool = MultiDocumentSearchTool(
            retriever=retriever,
            source_configs={
                "api": {"source_ids": ["s1"], "top_k": 3},
                "guide": {"source_ids": ["s2"], "top_k": 3},
            },
        )

        await tool.acall(query="test")

        # Should call aretrieve for each collection
        assert retriever.aretrieve.call_count == 2

    @pytest.mark.asyncio
    async def test_search_specific_collections(self):
        """acall should filter to specific collections."""
        retriever = MockRetriever()
        tool = MultiDocumentSearchTool(
            retriever=retriever,
            source_configs={
                "api": {"source_ids": ["s1"]},
                "guide": {"source_ids": ["s2"]},
                "faq": {"source_ids": ["s3"]},
            },
        )

        await tool.acall(query="test", collections=["api", "faq"])

        # Should only call for specified collections
        assert retriever.aretrieve.call_count == 2

    @pytest.mark.asyncio
    async def test_search_ignores_unknown_collections(self):
        """acall should ignore unknown collection names."""
        retriever = MockRetriever()
        tool = MultiDocumentSearchTool(
            retriever=retriever,
            source_configs={"api": {"source_ids": ["s1"]}},
        )

        await tool.acall(query="test", collections=["api", "unknown"])

        # Should only call for known collection
        assert retriever.aretrieve.call_count == 1

    @pytest.mark.asyncio
    async def test_output_structure(self):
        """acall should return properly structured output."""
        retriever = MockRetriever()
        tool = MultiDocumentSearchTool(
            retriever=retriever,
            source_configs={"api": {"source_ids": ["s1"]}},
        )

        output = await tool.acall(query="test")

        assert isinstance(output, ToolOutput)
        assert output.is_error is False
        assert "results_by_collection" in output.raw_output


class TestDocumentSearchToolSync:
    """Tests for synchronous call method."""

    def test_call_bridges_to_acall(self):
        """call() should bridge to acall()."""
        result = MockRetrievalResult(
            nodes=[{"content": "Test"}],
            sources=[MockSource(filename="test.pdf")],
            query="test",
        )
        retriever = MockRetriever(result)
        tool = DocumentSearchTool(retriever=retriever)

        output = tool.call(query="test")

        assert isinstance(output, ToolOutput)
        assert output.is_error is False


@pytest.mark.asyncio
async def test_document_assistant_runs_search_and_streams_citations(monkeypatch):
    from strands.models.openai import OpenAIModel

    from marie.rag.agent_assistant import DocumentAssistant, StreamEventType

    model = OpenAIModel(model_id="scripted", client_args={"api_key": "test"})
    questions = []

    async def stream(messages, tool_specs=None, system_prompt=None, **kwargs):
        yield {"messageStart": {"role": "assistant"}}
        if "toolResult" in messages[-1]["content"][0]:
            assert (
                "test.pdf"
                in messages[-1]["content"][0]["toolResult"]["content"][0]["text"]
            )
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "Answer "}}}
            yield {"contentBlockDelta": {"delta": {"text": "[test.pdf]"}}}
            reason = "end_turn"
        else:
            questions.append(messages)
            yield {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {"name": "document_search", "toolUseId": "search"}
                    }
                }
            }
            yield {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '{"query":"policies"}'}}
                }
            }
            reason = "tool_use"
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": reason}}

    monkeypatch.setattr(model, "stream", stream)
    retriever = MockRetriever()
    assistant = DocumentAssistant(
        retriever,
        model=model,
        source_ids=["manual"],
        search_top_k=2,
    )
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    result = assistant.chat("Find policies", history=history)
    expected_sources = [
        {"filename": "test.pdf", "page": 1, "source": "document_search"}
    ]
    expected_calls = [{"name": "document_search", "arguments": {"query": "policies"}}]
    assert result == {
        "response": "Answer [test.pdf]",
        "sources": expected_sources,
        "tool_calls": expected_calls,
    }
    assert questions[0][0]["content"] == [{"text": "Hello"}]
    retriever.aretrieve.assert_awaited_once_with(
        query="policies", source_ids=["manual"], top_k=2
    )

    assistant.set_source_ids(["handbook"])
    events = [event async for event in assistant.chat_stream("Find policies")]
    assert [event.type for event in events] == [
        StreamEventType.TOOL_CALL,
        StreamEventType.TOOL_RESULT,
        StreamEventType.SOURCES,
        StreamEventType.CONTENT,
        StreamEventType.CONTENT,
        StreamEventType.DONE,
    ]
    assert events[2].data == expected_sources
    assert events[-1].data == {"tool_calls": expected_calls, "source_count": 1}
    assert (
        "".join(event.data for event in events if event.type == StreamEventType.CONTENT)
        == result["response"]
    )
    retriever.aretrieve.assert_awaited_with(
        query="policies", source_ids=["handbook"], top_k=2
    )


@pytest.mark.asyncio
async def test_conversational_stream_remembers_only_completed_responses(monkeypatch):
    from strands.models.openai import OpenAIModel

    from marie.rag.agent_assistant import (
        ConversationalDocumentAssistant,
        StreamEventType,
    )

    model = OpenAIModel(model_id="offline", client_args={"api_key": "test"})
    calls = []

    async def stream(messages, *args, **kwargs):
        calls.append([block["text"] for msg in messages for block in msg["content"]])
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": "ans"}}}
        yield {"contentBlockDelta": {"delta": {"text": "wer"}}}
        yield {"contentBlockStop": {}}
        reason = "max_tokens" if calls[-1][-1] == "incomplete" else "end_turn"
        yield {"messageStop": {"stopReason": reason}}

    monkeypatch.setattr(model, "stream", stream)
    retriever = MockRetriever()
    with pytest.raises(ValueError, match="model options"):
        ConversationalDocumentAssistant(retriever=retriever, model=model, timeout=3)
    assistant = ConversationalDocumentAssistant(
        retriever=retriever, model=model, max_history=1
    )
    assistant.chat("first")
    assert [e.type async for e in assistant.chat_stream("second")][
        -1
    ] == StreamEventType.DONE
    assert [e.type async for e in assistant.chat_stream("incomplete")][
        -1
    ] == StreamEventType.ERROR
    assert calls == [
        ["first"],
        ["first", "answer", "second"],
        ["second", "answer", "incomplete"],
    ]
    assert assistant.history == [
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "answer"},
    ]
