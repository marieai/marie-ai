"""Configure Strands agents for Marie deployments."""

from __future__ import annotations

import os
from typing import Any

from strands.models import Model


def openai_model(
    model_id: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    max_retries: int = 0,
    params: dict[str, Any] | None = None,
    stream: bool = True,
) -> Model:
    """Configure the SDK's OpenAI provider for a hosted or local model."""
    from strands.models.openai import OpenAIModel

    client = {
        "api_key": api_key,
        "base_url": base_url
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_URL"),
        "timeout": timeout,
        "max_retries": max_retries,
    }
    return OpenAIModel(
        model_id=model_id,
        client_args={key: value for key, value in client.items() if value is not None},
        params=params or {},
        stream=stream,
    )
