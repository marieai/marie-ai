"""Conversation state management for Marie agent framework.

This module provides conversation persistence and state management
for maintaining context across agent interactions.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from concurrent.futures import Future
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime
from threading import RLock
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator
from strands.types.content import Message

logger = logging.getLogger("marie.executor.agent.conversation")


Scope = tuple[str | None, str | None, str | None]
ANONYMOUS: Scope = (None, None, None)


def conversation_scope(parameters: dict[str, Any]) -> Scope:
    """Scope history to the same caller identity used for plugin dispatch."""
    tenant = parameters.get("organization_id")
    workspace = parameters.get("workspace_id")
    user = parameters.get("user_id")
    return (
        str(tenant) if tenant is not None else None,
        str(workspace) if workspace is not None else None,
        str(user) if user is not None else None,
    )


class ConversationState(BaseModel):
    """State for a single conversation.

    Tracks messages, metadata, and timestamps for conversation management.
    """

    conversation_id: str = Field(..., description="Unique conversation identifier")
    messages: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Conversation messages",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional conversation metadata",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(),
        description="Creation timestamp",
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(),
        description="Last update timestamp",
    )

    @property
    def message_count(self) -> int:
        """Get number of messages in conversation."""
        return len(self.messages)

    @field_validator("messages", mode="before")
    @classmethod
    def _restore_text_history(
        cls, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Upgrade text turns written by deployments before native Strands history."""
        return [
            {"role": item["role"], "content": [{"text": item["content"]}]}
            if isinstance(item.get("content"), str)
            and item["role"] in {"user", "assistant"}
            else item
            for item in messages
        ]

    def add_message(self, message: Message) -> None:
        """Append a native Strands message without sharing mutable content blocks."""
        self.messages.append(deepcopy(message))
        self.updated_at = datetime.now()

    def get_messages(self, limit: Optional[int] = None) -> list[Message]:
        """Return a detached history for a request-scoped Strands agent."""
        return deepcopy(self.messages[-limit:] if limit else self.messages)

    def clear_messages(self) -> None:
        """Clear all messages from the conversation."""
        self.messages.clear()
        self.updated_at = datetime.now()


class ConversationStore:
    """In-memory conversation store with LRU eviction.

    Provides thread-safe conversation state management with automatic
    cleanup of old conversations.

    Example:
        ```python
        store = ConversationStore(max_conversations=100)

        # Add messages
        await store.add_message(
            "conv-1", {"role": "user", "content": [{"text": "Hello"}]}
        )
        await store.add_message(
            "conv-1", {"role": "assistant", "content": [{"text": "Hi there!"}]}
        )

        # Get history
        messages = await store.get_messages("conv-1")

        # Clear conversation
        await store.clear("conv-1")
        ```
    """

    def __init__(
        self,
        max_conversations: int = 1000,
        max_messages_per_conversation: int = 100,
        ttl_seconds: Optional[int] = 3600,
    ):
        """Initialize the conversation store.

        Args:
            max_conversations: Maximum number of conversations to keep
            max_messages_per_conversation: Max messages per conversation
            ttl_seconds: Time-to-live for conversations (None for no expiry)
        """
        self._conversations: OrderedDict[tuple[Scope, str], ConversationState] = (
            OrderedDict()
        )
        self._lock = RLock()
        self._turns: dict[tuple[Scope, str], deque[Future[None]]] = {}
        self._max_conversations = max_conversations
        self._max_messages = max_messages_per_conversation
        self._ttl_seconds = ttl_seconds

    @asynccontextmanager
    async def turn(self, conversation_id: str, scope: Scope) -> AsyncIterator[None]:
        """Serialize turns and clears for a single caller/conversation across event loops."""
        key = (scope, conversation_id)
        ticket: Future[None] = Future()
        with self._lock:
            queue = self._turns.setdefault(key, deque())
            queue.append(ticket)
            if len(queue) == 1:
                ticket.set_result(None)
        try:
            await asyncio.shield(asyncio.wrap_future(ticket))
            yield
        finally:
            with self._lock:
                was_first = queue[0] is ticket
                queue.remove(ticket)
                if not queue:
                    del self._turns[key]
                elif was_first:
                    queue[0].set_result(None)

    async def get_or_create(
        self,
        conversation_id: str,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        scope: Scope = ANONYMOUS,
    ) -> ConversationState:
        """Get or create a conversation.

        Args:
            conversation_id: Conversation identifier
            metadata: Optional initial metadata

        Returns:
            ConversationState instance
        """
        with self._lock:
            return self._get_or_create(conversation_id, metadata, scope=scope)

    def _get_or_create(
        self,
        conversation_id: str,
        metadata: dict[str, Any] | None = None,
        *,
        scope: Scope = ANONYMOUS,
    ) -> ConversationState:
        state = self._conversations.get((scope, conversation_id))
        if state is not None and not self._is_expired(state):
            self._conversations.move_to_end((scope, conversation_id))
            return state
        state = ConversationState(
            conversation_id=conversation_id, metadata=metadata or {}
        )
        self._conversations[scope, conversation_id] = state
        self._conversations.move_to_end((scope, conversation_id))
        self._evict_if_needed()
        return state

    async def get(
        self, conversation_id: str, *, scope: Scope = ANONYMOUS
    ) -> Optional[ConversationState]:
        """Get a conversation by ID.

        Args:
            conversation_id: Conversation identifier

        Returns:
            ConversationState or None if not found
        """
        with self._lock:
            state = self._conversations.get((scope, conversation_id))
            if state:
                # Check TTL
                if self._is_expired(state):
                    del self._conversations[scope, conversation_id]
                    return None
                # Move to end (LRU)
                self._conversations.move_to_end((scope, conversation_id))
            return state

    async def add_message(self, conversation_id: str, message: Message) -> None:
        """Add a native message to the conversation."""
        await self.add_messages(conversation_id, [message])

    async def add_messages(
        self, conversation_id: str, messages: list[Message], *, scope: Scope = ANONYMOUS
    ) -> None:
        """Append a complete guarded turn atomically and trim its oldest history."""
        with self._lock:
            state = self._get_or_create(conversation_id, scope=scope)
            for message in messages:
                state.add_message(message)
            if len(state.messages) > self._max_messages:
                del state.messages[: len(state.messages) - self._max_messages]

    async def get_messages(
        self,
        conversation_id: str,
        limit: Optional[int] = None,
        *,
        scope: Scope = ANONYMOUS,
    ) -> List[Message]:
        """Get messages from a conversation.

        Args:
            conversation_id: Conversation identifier
            limit: Optional message limit

        Returns:
            List of Messages (empty if conversation not found)
        """
        state = await self.get(conversation_id, scope=scope)
        if state is None:
            return []
        with self._lock:
            return state.get_messages(limit)

    async def update_metadata(
        self,
        conversation_id: str,
        metadata: Dict[str, Any],
    ) -> None:
        """Update conversation metadata.

        Args:
            conversation_id: Conversation identifier
            metadata: Metadata to merge
        """
        state = await self.get(conversation_id)
        if state:
            with self._lock:
                state.metadata.update(metadata)
                state.updated_at = datetime.now()

    async def clear(self, conversation_id: str, *, scope: Scope = ANONYMOUS) -> bool:
        """Clear a conversation.

        Args:
            conversation_id: Conversation identifier

        Returns:
            True if cleared, False if not found
        """
        async with self.turn(conversation_id, scope):
            with self._lock:
                return (
                    self._conversations.pop((scope, conversation_id), None) is not None
                )

    async def list_conversations(
        self,
        limit: Optional[int] = None,
        *,
        scope: Scope = ANONYMOUS,
    ) -> List[Dict[str, Any]]:
        """List all conversations.

        Args:
            limit: Optional limit on results

        Returns:
            List of conversation summaries
        """
        with self._lock:
            # Clean expired conversations
            self._clean_expired()

            conversations = []
            items = [
                (conv_id, state)
                for (owner, conv_id), state in self._conversations.items()
                if owner == scope
            ]
            if limit:
                items = items[-limit:]

            for conv_id, state in items:
                conversations.append(
                    {
                        "conversation_id": conv_id,
                        "message_count": state.message_count,
                        "created_at": state.created_at.isoformat(),
                        "updated_at": state.updated_at.isoformat(),
                        "metadata": state.metadata,
                    }
                )

            return conversations

    async def cleanup(self) -> int:
        """Clean up expired conversations.

        Returns:
            Number of conversations removed
        """
        with self._lock:
            return self._clean_expired()

    def _evict_if_needed(self) -> None:
        """Evict oldest conversations if over limit."""
        while len(self._conversations) > self._max_conversations:
            # Remove oldest (first item)
            oldest_id = next(iter(self._conversations))
            del self._conversations[oldest_id]
            logger.debug(f"Evicted conversation: {oldest_id}")

    def _is_expired(self, state: ConversationState) -> bool:
        """Check if a conversation is expired.

        Args:
            state: Conversation state

        Returns:
            True if expired
        """
        if self._ttl_seconds is None:
            return False

        age = (datetime.now() - state.updated_at).total_seconds()
        return age > self._ttl_seconds

    def _clean_expired(self) -> int:
        """Remove expired conversations.

        Returns:
            Number removed
        """
        if self._ttl_seconds is None:
            return 0

        expired = [
            conv_id
            for conv_id, state in self._conversations.items()
            if self._is_expired(state)
        ]

        for conv_id in expired:
            del self._conversations[conv_id]

        if expired:
            logger.debug(f"Cleaned {len(expired)} expired conversations")

        return len(expired)
