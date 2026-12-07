"""Validated Marie domain tools for the Strands tool registry."""

from __future__ import annotations

import asyncio
import json
import logging
from abc import abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from marie.instrumentation import MAX_FIELD_BYTES, start_span
from openinference.semconv.trace import SpanAttributes
from opentelemetry import trace as trace_api
from opentelemetry.trace import StatusCode
from pydantic import BaseModel, Field, ValidationError
from strands.types.tools import AgentTool as StrandsTool
from strands.types.tools import ToolResult, ToolSpec, ToolUse

logger = logging.getLogger("marie.agent.tools")


@dataclass
class ToolMetadata:
    """Metadata describing a tool's interface.

    Attributes:
        name: Tool name (used for registration and function calling)
        description: Human-readable description of what the tool does
        fn_schema: Pydantic model defining the input parameters
    """

    name: str
    description: str
    fn_schema: type[BaseModel] | None = None
    parameters: dict[str, Any] | None = None

    def get_parameters_dict(self) -> dict[str, Any]:
        """Return the JSON Schema presented to the model."""
        if self.parameters is not None:
            return self.parameters

        if self.fn_schema is None:
            return {"type": "object", "properties": {}}

        return self.fn_schema.model_json_schema()


class ToolOutput(BaseModel):
    """Output from a tool execution.

    Attributes:
        content: String representation of the output
        tool_name: Name of the tool that produced this output
        raw_input: Original input parameters
        raw_output: Raw output before string conversion
        is_error: Whether the execution resulted in an error
    """

    content: str = Field(..., description="String content of the output")
    tool_name: str = Field(..., description="Name of the tool")
    raw_input: dict[str, Any] = Field(
        default_factory=dict, description="Raw input parameters"
    )
    raw_output: Any = Field(default=None, description="Raw output before conversion")
    is_error: bool = Field(default=False, description="Whether this is an error output")

    def __str__(self) -> str:
        return self.content


class AgentTool(StrandsTool):
    """Expose a validated Marie domain operation as a native Strands tool."""

    # Tool subclasses with deployment-specific constructors may omit super().__init__.
    _is_dynamic = False

    @property
    def tool_name(self) -> str:
        return self.name

    @property
    def tool_spec(self) -> ToolSpec:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {"json": self.metadata.get_parameters_dict()},
        }

    @property
    def tool_type(self) -> str:
        return "python"

    async def stream(
        self, tool_use: ToolUse, invocation_state: dict[str, Any], **kwargs: Any
    ) -> AsyncIterator[ToolResult]:
        result = await self.safe_acall(tool_use["input"])
        yield {
            "toolUseId": tool_use["toolUseId"],
            "status": "error" if result.is_error else "success",
            "content": [{"text": result.content}],
        }

    @property
    @abstractmethod
    def metadata(self) -> ToolMetadata:
        """Return the tool's metadata."""
        pass

    @property
    def name(self) -> str:
        """Get the tool name."""
        return self.metadata.name

    @property
    def description(self) -> str:
        """Get the tool description."""
        return self.metadata.description

    @abstractmethod
    def call(self, *args: Any, **kwargs: Any) -> ToolOutput:
        """Execute the tool synchronously.

        Args:
            *args: Positional arguments
            **kwargs: Keyword arguments matching fn_schema

        Returns:
            ToolOutput with the result
        """
        pass

    async def acall(self, *args: Any, **kwargs: Any) -> ToolOutput:
        """Execute the tool asynchronously.

        Default implementation runs the sync call in a thread pool.
        Override for true async implementations.

        Args:
            *args: Positional arguments
            **kwargs: Keyword arguments matching fn_schema

        Returns:
            ToolOutput with the result
        """
        return await asyncio.to_thread(self.call, *args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> ToolOutput:
        """Make the tool callable directly."""
        return self.call(*args, **kwargs)

    async def safe_acall(
        self, tool_args: str | dict[str, Any] = "{}", **kwargs: Any
    ) -> ToolOutput:
        """Validate and trace one domain-tool invocation, including failures."""
        span = start_span(
            trace_api.get_tracer("marie.agent.tools"),
            f"tool:{self.name}",
            span_kind="tool",
        )
        args = {}
        try:
            span.set_attribute(SpanAttributes.TOOL_NAME, self.name)
            if isinstance(tool_args, str):
                try:
                    tool_args = json.loads(tool_args)
                except json.JSONDecodeError:
                    tool_args = {"input": tool_args}
            if not isinstance(tool_args, dict):
                raise ValueError("Tool arguments must be an object")
            args = {**tool_args, **kwargs}
            preview = str(args)[:MAX_FIELD_BYTES]
            span.set_attribute(SpanAttributes.TOOL_PARAMETERS, preview)
            span.set_input({"tool_name": self.name, "args_preview": preview})

            schema = self.metadata.fn_schema
            if schema is not None:
                try:
                    args = schema.model_validate(args).model_dump()
                except ValidationError as exc:
                    message = f"Argument validation failed: {exc}"
                    span.set_status(StatusCode.ERROR, message)
                    return ToolOutput(
                        content=message,
                        tool_name=self.name,
                        raw_input=args,
                        is_error=True,
                    )

            result = await self.acall(**args)
            try:
                span.set_attribute(
                    SpanAttributes.OUTPUT_VALUE, str(result.content)[:2000]
                )
            except Exception:
                pass
            if result.is_error:
                span.set_status(StatusCode.ERROR, str(result.content)[:200])
            else:
                span.set_status(StatusCode.OK)
            return result
        except Exception as exc:
            message = f"An error occurred when calling tool `{self.name}`: {type(exc).__name__}: {exc}"
            logger.warning("%s", message)
            span.record_exception(exc)
            span.set_status(StatusCode.ERROR, message)
            return ToolOutput(
                content=message, tool_name=self.name, raw_input=args, is_error=True
            )
        finally:
            span.end()
