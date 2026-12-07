"""Document Assistant for tool-based RAG.

This module provides a specialized assistant for document Q&A that uses
the DocumentSearchTool for agentic retrieval. The assistant decides when
to search documents and synthesizes answers with citations.
"""

from __future__ import annotations

import logging
from contextlib import aclosing
from dataclasses import dataclass
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Dict,
    List,
    Optional,
)

from marie.agent.runtime import openai_model
from strands import Agent, tool
from strands.models import Model
from strands.types.content import Message
from strands.types.tools import ToolContext

from marie.rag.agent_document_search import DocumentSearchTool

if TYPE_CHECKING:
    from marie.rag.retriever import RAGRetriever

logger = logging.getLogger("marie.rag.agent_assistant")


class StreamEventType(str, Enum):
    """Types of events emitted during streaming chat."""

    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    SOURCES = "sources"
    CONTENT = "content"
    DONE = "done"
    ERROR = "error"


@dataclass
class StreamEvent:
    """Event emitted during streaming chat."""

    type: StreamEventType
    data: Any = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "type": self.type.value,
            "data": self.data,
        }


class DocumentAssistant:
    """Document Q&A assistant with tool-based RAG.

    A specialized assistant that provides document Q&A capabilities using
    the modern agentic RAG pattern. The agent has access to a document_search
    tool and decides when to search based on the user's question.

    Features:
    - Tool-based retrieval (agent decides when to search)
    - Multi-query support (agent can search multiple times)
    - Citation tracking and formatting
    - Streaming responses with tool call events
    - Configurable system prompt

    Example:
        ```python
        from marie.rag import RAGRetriever
        from marie.rag.agent_assistant import DocumentAssistant

        # Setup retriever
        retriever = RAGRetriever(vector_store=store, embeddings=embeddings)

        # Create assistant
        assistant = DocumentAssistant(
            model="gpt-4o-mini",
            retriever=retriever,
            source_ids=["api_docs", "user_guide"],
        )

        # Chat with streaming
        async for event in assistant.chat_stream(
            message="What authentication methods are supported?",
            history=[],
        ):
            if event.type == StreamEventType.CONTENT:
                print(event.data, end="", flush=True)
            elif event.type == StreamEventType.SOURCES:
                print(f"\\n\\nSources: {event.data}")
        ```

    Streaming Events (SSE pattern):
        - tool_call: Agent is calling a tool {"name": "...", "arguments": {...}}
        - tool_result: Tool returned results {"name": "...", "result": "..."}
        - sources: Citations for the response [SourceCitation, ...]
        - content: Text content chunk (for streaming output)
        - done: Chat complete {"conversation_id": "...", "tool_calls": [...]}
    """

    DOCUMENT_ASSISTANT_PROMPT = """You are a helpful document assistant. You have access to the user's uploaded documents through the document_search tool.

When answering questions:
1. Use document_search to find relevant information in the documents
2. Cite your sources using the filenames provided in the search results
3. If you can't find information in the documents, say so clearly
4. You can search multiple times with different queries if needed
5. Synthesize information from multiple sources when relevant

Always provide accurate citations in your response. When citing, use the format [filename] or [filename, p.X] for specific pages.

If the user's question doesn't require searching documents (e.g., general greetings, clarifying questions), respond directly without searching."""

    def __init__(
        self,
        retriever: "RAGRetriever",
        source_ids: Optional[List[str]] = None,
        *,
        model: str | Model,
        system_message: Optional[str] = None,
        additional_tools: Optional[List[Any]] = None,
        name: str = "document_assistant",
        description: str = "Assistant for answering questions about documents",
        max_iterations: int = 10,
        search_top_k: int = 5,
        **model_options: Any,
    ) -> None:
        """Use a configured Strands model or an OpenAI-compatible model ID."""
        if not isinstance(model, str) and model_options:
            raise ValueError("Pass model options when constructing the Strands model")
        self._model = (
            openai_model(model, **model_options) if isinstance(model, str) else model
        )
        self._retriever = retriever
        self._source_ids = None if source_ids is None else list(source_ids)
        self._top_k = search_top_k
        self._system_message = system_message or self.DOCUMENT_ASSISTANT_PROMPT
        self._tools = list(additional_tools or [])
        self._max_iterations = max_iterations
        self.name = name
        self.description = description

    def _agent_for_question(
        self,
        history: list[dict[str, str]] | None,
        citations: dict[str, list[dict[str, Any]]],
    ) -> Agent:
        search = DocumentSearchTool(
            self._retriever,
            available_sources=self._source_ids,
            default_top_k=self._top_k,
        )

        @tool(context=True)
        async def document_search(
            query: str,
            tool_context: ToolContext,
            source_ids: list[str] | None = None,
            top_k: int | None = None,
        ) -> str:
            """Search available documents for passages and citations relevant to the query."""
            output = await search.acall(query=query, source_ids=source_ids, top_k=top_k)
            if output.is_error:
                raise RuntimeError(output.content)
            citations[tool_context.tool_use["toolUseId"]] = [
                {
                    "filename": item["filename"],
                    "page": item.get("page"),
                    "source": "document_search",
                }
                for item in output.raw_output["sources"]
            ]
            return output.content

        messages: list[Message] = []
        for entry in history or []:
            role = entry.get("role", "user")
            if role not in ("user", "assistant"):
                raise ValueError(f"Unsupported conversation history role: {role}")
            messages.append(
                {"role": role, "content": [{"text": entry.get("content", "")}]}
            )
        return Agent(
            model=self._model,
            tools=[document_search, *self._tools],
            messages=messages,
            name=self.name,
            description=self.description,
            system_prompt=self._system_message,
            callback_handler=None,
        )

    def chat(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Answer a question with the sources and tools used during this turn."""
        citations: dict[str, list[dict[str, Any]]] = {}
        agent = self._agent_for_question(history, citations)
        offset = len(agent.messages)
        result = agent(message, limits={"turns": self._max_iterations}, **kwargs)
        if result.stop_reason not in ("end_turn", "stop_sequence"):
            raise RuntimeError(f"Document assistant stopped with {result.stop_reason}")
        calls = [
            block["toolUse"]
            for item in agent.messages[offset:]
            for block in item["content"]
            if "toolUse" in block
        ]
        return {
            "response": "".join(
                block.get("text", "") for block in result.message["content"]
            ),
            "sources": [
                citation
                for call in calls
                for citation in citations.get(call["toolUseId"], [])
            ],
            "tool_calls": [
                {"name": call["name"], "arguments": call["input"]} for call in calls
            ],
        }

    async def chat_stream(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream text, tool calls, retrieval citations and the final status."""
        citations: dict[str, list[dict[str, Any]]] = {}
        calls: dict[str, dict[str, Any]] = {}
        try:
            agent = self._agent_for_question(history, citations)
            async with aclosing(
                agent.stream_async(
                    message, limits={"turns": self._max_iterations}, **kwargs
                )
            ) as events:
                async for event in events:
                    if event.get("data"):
                        yield StreamEvent(StreamEventType.CONTENT, event["data"])
                    for block in event.get("message", {}).get("content", []):
                        if "toolUse" in block:
                            call = block["toolUse"]
                            details = {"name": call["name"], "arguments": call["input"]}
                            calls[call["toolUseId"]] = details
                            yield StreamEvent(StreamEventType.TOOL_CALL, details)
                        elif "toolResult" in block:
                            result = block["toolResult"]
                            call_id = result["toolUseId"]
                            output = "".join(
                                part.get("text", "") for part in result["content"]
                            )
                            yield StreamEvent(
                                StreamEventType.TOOL_RESULT,
                                {
                                    "name": calls[call_id]["name"],
                                    "result": (
                                        output
                                        if len(output) <= 500
                                        else output[:500] + "..."
                                    ),
                                },
                            )
                            if citations.get(call_id):
                                yield StreamEvent(
                                    StreamEventType.SOURCES, citations[call_id]
                                )
                    if "result" in event:
                        reason = event["result"].stop_reason
                        if reason not in ("end_turn", "stop_sequence"):
                            raise RuntimeError(
                                f"Document assistant stopped with {reason}"
                            )
                        yield StreamEvent(
                            StreamEventType.DONE,
                            {
                                "tool_calls": list(calls.values()),
                                "source_count": sum(map(len, citations.values())),
                            },
                        )
        except Exception as exc:
            logger.exception("Document assistant stream failed")
            yield StreamEvent(StreamEventType.ERROR, {"error": str(exc)})

    def get_source_ids(self) -> Optional[List[str]]:
        """Get the sources available to the document search tool."""
        return None if self._source_ids is None else list(self._source_ids)

    def set_source_ids(self, source_ids: List[str]) -> None:
        """Set the sources available to subsequent requests."""
        self._source_ids = list(source_ids)


class ConversationalDocumentAssistant(DocumentAssistant):
    """Document assistant with persistent conversation memory.

    Extends DocumentAssistant with automatic conversation tracking,
    making it easier to maintain multi-turn conversations.
    """

    def __init__(
        self,
        conversation_id: Optional[str] = None,
        max_history: int = 20,
        **kwargs: Any,
    ):
        """Initialize with conversation tracking.

        Args:
            conversation_id: Unique ID for this conversation.
            max_history: Maximum completed question-answer pairs to keep in history.
            **kwargs: DocumentAssistant arguments.
        """
        super().__init__(**kwargs)
        self._conversation_id = conversation_id
        self._max_history = max_history
        self._history: List[Dict[str, str]] = []

    @property
    def conversation_id(self) -> Optional[str]:
        return self._conversation_id

    @property
    def history(self) -> List[Dict[str, str]]:
        return list(self._history)

    def chat(
        self,
        message: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Chat with automatic history management.

        Args:
            message: User message.
            **kwargs: Additional arguments.

        Returns:
            Response dictionary with sources.
        """
        result = super().chat(message, history=self._history, **kwargs)
        self._record_turn(message, result["response"])
        return result

    def _record_turn(self, message: str, response: str) -> None:
        self._history.extend(
            [
                {"role": "user", "content": message},
                {"role": "assistant", "content": response},
            ]
        )
        del self._history[: max(0, len(self._history) - 2 * self._max_history)]

    async def chat_stream(
        self, message: str, **kwargs: Any
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream a conversation turn and remember its completed response."""
        chunks: list[str] = []
        async with aclosing(
            super().chat_stream(message, history=self._history, **kwargs)
        ) as events:
            async for event in events:
                if event.type == StreamEventType.CONTENT:
                    chunks.append(event.data)
                elif event.type == StreamEventType.TOOL_CALL:
                    chunks.clear()
                elif event.type == StreamEventType.DONE:
                    self._record_turn(message, "".join(chunks))
                yield event

    def clear_history(self) -> None:
        """Clear conversation history."""
        self._history = []

    def add_to_history(self, role: str, content: str) -> None:
        """Manually add a message to history."""
        self._history.append({"role": role, "content": content})
