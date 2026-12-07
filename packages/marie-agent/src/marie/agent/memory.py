"""A Strands memory store backed by a tenant-scoped Mem0 client."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from strands.memory import (
    AddMessagesContext,
    ExtractionConfig,
    InvocationTrigger,
    MemoryEntry,
    MemoryStore,
    SearchOptions,
)
from strands.types.content import Message

if TYPE_CHECKING:
    from mem0 import AsyncMemory


class Mem0Store(MemoryStore):
    """Retrieve and save memories under the application's authenticated identity."""

    name = "mem0"
    description = "Memories from previous conversations with the current user"
    max_search_results = 5
    writable = True

    def __init__(
        self,
        client: AsyncMemory,
        *,
        tenant_id: str,
        user_id: str,
        agent_id: str | None = None,
        auto_store: bool = True,
    ) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("Mem0 requires a tenant_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("Mem0 requires a user_id")
        self._client = client
        # Encode the pair unambiguously even if identifiers contain separators.
        self._scope = {
            "user_id": json.dumps([tenant_id, user_id], separators=(",", ":"))
        }
        if agent_id:
            self._scope["agent_id"] = agent_id
        self.extraction: ExtractionConfig | bool = (
            {"trigger": InvocationTrigger()} if auto_store else False
        )

    async def search(
        self, query: str, options: SearchOptions | None = None
    ) -> list[MemoryEntry]:
        limit = (options or {}).get("max_search_results", self.max_search_results)
        result = await self._client.search(
            query, filters=self._scope.copy(), top_k=limit
        )
        return [
            MemoryEntry(content=entry["memory"])
            for entry in result["results"]
            if entry.get("memory")
        ]

    async def add_messages(
        self, messages: list[Message], context: AddMessagesContext | None = None
    ) -> None:
        exchange = []
        for message in messages:
            text = "\n".join(
                block["text"] for block in message["content"] if block.get("text")
            )
            if text:
                exchange.append({"role": message["role"], "content": text})
        if exchange:
            await self._client.add(exchange, **self._scope)
