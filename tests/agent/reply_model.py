"""Offline Strands model for scripted text replies and transport errors."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from copy import deepcopy
from typing import Any

from strands.models import Model


class ReplyModel(Model):
    def __init__(self, *replies: str | dict | Exception) -> None:
        self.replies = replies
        self.requests = []

    def get_config(self) -> dict:
        return {"model_id": "executor-test"}

    def update_config(self, **kwargs: Any) -> None:
        raise NotImplementedError

    def structured_output(self, **kwargs: Any) -> AsyncIterator[dict]:
        raise NotImplementedError

    async def stream(
        self, messages: list, tool_specs: list, system_prompt: str, **kwargs: Any
    ) -> AsyncIterator[dict]:
        reply = self.replies[min(len(self.requests), len(self.replies) - 1)]
        self.requests.append(deepcopy(messages))
        if isinstance(reply, Exception):
            raise reply
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(reply, dict):
            yield {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {"toolUseId": "test-call", "name": reply["name"]}
                    }
                }
            }
            yield {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": json.dumps(reply["input"])}}
                }
            }
            stop_reason = "tool_use"
        else:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": reply}}}
            stop_reason = "end_turn"
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": stop_reason}}
