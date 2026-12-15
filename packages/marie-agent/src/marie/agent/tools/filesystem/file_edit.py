"""File edit tool for agent framework."""

from __future__ import annotations

import json
from pathlib import Path

from marie.agent.tools.base import AgentTool, ToolMetadata, ToolOutput
from pydantic import BaseModel, Field


class FileEditInput(BaseModel):
    """Input schema for FileEditTool."""

    path: str = Field(..., description="Path to the file to edit")
    old_text: str = Field(..., description="Text to replace")
    new_text: str = Field(..., description="Replacement text")
    replace_all: bool = Field(False, description="Replace every matching occurrence")


class FileEditTool(AgentTool):
    """Replace matching text in a file."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="file_edit",
            description="Replace matching text in a file.",
            fn_schema=FileEditInput,
        )

    def call(
        self, path: str, old_text: str, new_text: str, replace_all: bool = False
    ) -> ToolOutput:
        raw_input = {
            "path": path,
            "old_text": old_text,
            "new_text": new_text,
            "replace_all": replace_all,
        }
        try:
            file_path = Path(path).expanduser()
            content = file_path.read_text(encoding="utf-8")
            occurrences = content.count(old_text)
            if occurrences == 0:
                raise ValueError("Text to replace was not found")
            if not replace_all and occurrences != 1:
                raise ValueError(
                    f"Expected one matching occurrence, found {occurrences}; set replace_all to replace each"
                )
            updated = (
                content.replace(old_text, new_text)
                if replace_all
                else content.replace(old_text, new_text, 1)
            )
            file_path.write_text(updated, encoding="utf-8")
            result = {
                "success": True,
                "path": str(file_path),
                "replacements": occurrences if replace_all else 1,
            }
            return ToolOutput(
                content=json.dumps(result),
                tool_name=self.name,
                raw_input=raw_input,
                raw_output=result,
            )
        except Exception as exc:
            result = {"error": str(exc), "path": path}
            return ToolOutput(
                content=json.dumps(result),
                tool_name=self.name,
                raw_input=raw_input,
                raw_output=result,
                is_error=True,
            )
