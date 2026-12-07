"""Fixtures for validating Marie tools independently of a model."""

import json
from typing import List, Optional

import pytest
from marie.agent.tools import AgentTool, ToolMetadata, ToolOutput


class MockSearchTool(AgentTool):
    """Mock search tool for testing."""

    def __init__(self, results: Optional[List[str]] = None):
        self._results = results or ["Result 1", "Result 2", "Result 3"]

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="mock_search",
            description="Search for information. Returns relevant results.",
            fn_schema=None,
        )

    @property
    def name(self) -> str:
        return "mock_search"

    def call(self, **kwargs) -> ToolOutput:
        """Execute search with keyword arguments."""
        query = kwargs.get("query", kwargs.get("input", ""))
        result = json.dumps({"query": query, "results": self._results})
        return ToolOutput(
            content=result,
            tool_name=self.name,
            raw_input=kwargs,
            raw_output=result,
            is_error=False,
        )


class MockCalculatorTool(AgentTool):
    """Mock calculator tool for testing."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="mock_calculator",
            description="Perform mathematical calculations.",
            fn_schema=None,
        )

    @property
    def name(self) -> str:
        return "mock_calculator"

    def call(self, **kwargs) -> ToolOutput:
        """Execute calculation with keyword arguments."""
        expression = kwargs.get("expression", kwargs.get("input", "0"))
        try:
            # Safe evaluation for testing
            result = eval(expression, {"__builtins__": {}}, {})
            content = json.dumps({"expression": expression, "result": result})
            is_error = False
        except Exception as e:
            content = json.dumps({"error": str(e)})
            is_error = True

        return ToolOutput(
            content=content,
            tool_name=self.name,
            raw_input=kwargs,
            raw_output=content,
            is_error=is_error,
        )


class FailingTool(AgentTool):
    """Tool that always fails, for error handling tests."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="failing_tool",
            description="A tool that always fails.",
            fn_schema=None,
        )

    @property
    def name(self) -> str:
        return "failing_tool"

    def call(self, **kwargs) -> ToolOutput:
        """This tool always raises an error."""
        raise RuntimeError("This tool always fails!")


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_search_tool():
    """Provide a mock search tool."""
    return MockSearchTool()


@pytest.fixture
def mock_calculator_tool():
    """Provide a mock calculator tool."""
    return MockCalculatorTool()


@pytest.fixture
def failing_tool():
    """Provide a tool that always fails."""
    return FailingTool()
