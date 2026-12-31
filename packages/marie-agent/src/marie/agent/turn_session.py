"""Bridge one worker-owned checkpoint to one sandboxed Strands invocation."""

import json
from typing import Any
from uuid import uuid4

from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.session import SnapshotSessionManager
from strands.storage import InMemoryStorage

SESSION_FIELDS = {
    "state",
    "conversation_manager_state",
    "model_state",
    "interrupt_state",
}


def session_state(snapshot: dict) -> dict:
    """Allow legacy messages and completed session state, never runtime instructions or pending actions."""
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("scope") != "agent"
        or snapshot.get("schema_version") != "1.0"
        or not isinstance(data := snapshot.get("data"), dict)
        or not isinstance(data.get("messages"), list)
        or data.keys() - SESSION_FIELDS - {"messages"}
    ):
        raise ValueError("Invalid conversation snapshot")
    state = {name: data[name] for name in SESSION_FIELDS if name in data}
    if any(not isinstance(value, dict) for value in state.values()):
        raise ValueError("Invalid agent session state")
    manager = state.get("conversation_manager_state")
    if manager is not None and (
        manager.get("__name__") != SlidingWindowConversationManager.__name__
        or type(manager.get("removed_message_count")) is not int
        or manager["removed_message_count"] < 0
        or type(manager.get("model_call_count", 0)) is not int
        or manager.get("model_call_count", 0) < 0
    ):
        raise ValueError("Invalid conversation manager state")
    interrupts = state.get("interrupt_state")
    if interrupts is not None and (
        interrupts.keys() != {"activated", "interrupts", "context"}
        or interrupts["activated"] is not False
        or interrupts["interrupts"] != {}
        or not isinstance(interrupts["context"], dict)
        or "tool_use_message" in interrupts["context"]
    ):
        raise ValueError("Pending actions require a review checkpoint")
    return state


class TurnSession(InMemoryStorage):
    """Stage the SDK's latest snapshot until the host validates and publishes the turn."""

    def __init__(self, session: str) -> None:
        super().__init__()
        if not isinstance(session, str):
            raise ValueError("Expected a serialized conversation snapshot")
        previous = json.loads(session)
        self._previous: bytes | None = None
        self.session_id = str(uuid4())
        if previous is not None:
            session_state(previous)
            self.session_id = previous.get("app_data", {}).get(
                "session_id", self.session_id
            )
            if previous["data"] != {"messages": []}:
                self._previous = session.encode()
        self._saved: bytes | None = None

    async def read(self, key: str) -> bytes | None:
        # The manager chooses its own key. Each invocation has one private store.
        if self._previous is not None:
            await super().write(key, self._previous)
            self._previous = None
        return await super().read(key)

    async def write(self, key: str, data: bytes) -> None:
        await super().write(key, data)
        self._saved = data

    def options(self) -> dict[str, Any]:
        """Keep the worker's 128 messages plus one complete turn (66)."""
        return {
            "session_manager": SnapshotSessionManager(
                session_id=self.session_id, storage=self
            ),
            "conversation_manager": SlidingWindowConversationManager(window_size=194),
        }

    def completed(self, task: str) -> dict:
        """Export session state and just the new messages. History belongs to the host."""
        if self._saved is None:
            raise ValueError("Missing Strands session snapshot")
        snapshot = json.loads(self._saved)
        return completed_turn(snapshot, task)


def completed_turn(snapshot: dict, task: str) -> dict:
    """Return just this turn, excluding runtime instructions and pending actions."""
    data = snapshot["data"]
    # Always use the current authorized instructions from the package and worker.
    data.pop("system_prompt", None)
    session_state(snapshot)
    messages = data["messages"]
    for i in reversed(range(len(messages))):
        if messages[i]["role"] == "user" and messages[i]["content"] == [{"text": task}]:
            data["messages"] = messages[i:]
            # Provider reasoning is private to inference and cannot be replayed as chat history.
            for message in data["messages"]:
                if message["role"] == "assistant":
                    message["content"] = [
                        block
                        for block in message["content"]
                        if block.keys() != {"reasoningContent"}
                    ]
            return snapshot
    raise ValueError("Incomplete conversation turn")
