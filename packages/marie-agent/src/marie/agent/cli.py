"""Shared model, attachment, and terminal helpers for Strands agent CLIs."""

from __future__ import annotations

import io
import mimetypes
import os
from pathlib import Path
from typing import cast, get_args

from marie.agent.runtime import openai_model
from strands import Agent
from strands.models.model import Model
from strands.types.content import ContentBlock
from strands.types.media import DocumentFormat, ImageFormat


def create_model(model: str | None = None) -> Model:
    """Use OPENAI_API_KEY and OPENAI_BASE_URL (or OPENAI_API_URL)."""
    return openai_model(model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini")


def file_prompt(task: str, filename: str) -> list[ContentBlock]:
    """Attach the file and include its local path for document and image tools."""
    path = Path(filename)
    blocks: list[ContentBlock] = [{"text": f"{task}\nFile path: {path}"}]
    extension = path.suffix.lower().lstrip(".")
    image_format = "jpeg" if extension == "jpg" else extension
    if image_format in get_args(ImageFormat):
        blocks.append(
            {
                "image": {
                    "format": cast(ImageFormat, image_format),
                    "source": {"bytes": path.read_bytes()},
                }
            }
        )
    elif (mimetypes.guess_type(path)[0] or "").startswith("image/"):
        from PIL import Image

        with Image.open(path) as image, io.BytesIO() as buffer:
            image.convert("RGB").save(buffer, format="PNG")
            blocks.append(
                {"image": {"format": "png", "source": {"bytes": buffer.getvalue()}}}
            )
    elif extension in get_args(DocumentFormat):
        blocks.append(
            {
                "document": {
                    "format": cast(DocumentFormat, extension),
                    "name": path.name,
                    "source": {"bytes": path.read_bytes()},
                }
            }
        )
    return blocks


def print_turn(
    agent: Agent,
    prompt: str | list[ContentBlock],
    *,
    debug: bool = False,
    turns: int = 10,
) -> None:
    """Run a turn and optionally show model messages and tool results."""
    previous = len(agent.messages)
    result = agent(prompt, limits={"turns": turns})
    if debug:
        for message in agent.messages[previous:]:
            print(f"[{message['role']}]")
            for block in message["content"]:
                if "image" in block or "document" in block:
                    print("(file attachment)")
                else:
                    print(block)
    print(result)
