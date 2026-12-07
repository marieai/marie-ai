"""Cover SDK tool registration and Marie domain tool calls."""

import json

import pytest
from marie.agent.tools import FileReadTool, ToolMetadata, ToolOutput
from strands import Agent, tool
from strands.models.openai import OpenAIModel

from marie.executor.agent.tools.registry import resolve_executor_tools


def test_resolve_native_and_domain_tools(mock_search_tool):
    @tool(name="lookup")
    def find(term: str) -> str:
        """Look up a term."""
        return term

    tools = resolve_executor_tools([find, mock_search_tool])
    assert tools == {"lookup": find, "mock_search": mock_search_tool}


def test_resolve_function_through_sdk():
    async def double(value: int) -> int:
        """Double a number."""
        return value * 2

    tools = resolve_executor_tools([double])
    agent = Agent(
        model=OpenAIModel(model_id="local", client_args={"api_key": "test"}),
        tools=list(tools.values()),
        callback_handler=None,
    )
    (spec,) = agent.tool_registry.get_all_tool_specs()
    assert spec["name"] == "double"
    assert spec["inputSchema"]["json"]["properties"]["value"]["type"] == "integer"
    result = agent.tool.double(value=6)
    assert result["status"] == "success"
    assert result["content"] == [{"text": "12"}]


def test_resolve_named_domain_tools_from_configuration(tmp_path):
    (tmp_path / "note.txt").write_text("Hello")
    resolved = resolve_executor_tools(
        ["file_list", {"name": "file_read", "root_dir": tmp_path}]
    )
    assert set(resolved) == {"file_list", "file_read"}
    reader = resolved["file_read"]
    assert isinstance(reader, FileReadTool)
    assert "Hello" in reader.call(path="note.txt").content


@pytest.mark.parametrize("spec", ["unknown_tool", {}, {"name": "unknown_tool"}])
def test_unknown_configured_tool_reports_name(spec):
    with pytest.raises(ValueError, match="Unknown configured tool"):
        resolve_executor_tools([spec])


def test_invalid_tool_spec_is_rejected():
    with pytest.raises(TypeError, match="Unsupported tool specification"):
        resolve_executor_tools([123])


class TestToolCalling:
    """Test tool calling and error handling."""

    def test_tool_call_success(self, mock_calculator_tool):
        """Test successful tool call."""
        result = mock_calculator_tool.call(expression="2 + 2")
        assert isinstance(result, ToolOutput)
        data = json.loads(result.content)
        assert data["result"] == 4

    @pytest.mark.asyncio
    async def test_tool_call_with_string_params(self, mock_search_tool):
        """Test tool call with string parameters via safe_acall."""
        result = await mock_search_tool.safe_acall('{"query": "test"}')
        assert isinstance(result, ToolOutput)
        data = json.loads(result.content)
        assert data["query"] == "test"
        assert "results" in data

    @pytest.mark.asyncio
    async def test_tool_safe_call_error_handling(self, failing_tool):
        """Test safe_acall handles errors gracefully."""
        result = await failing_tool.safe_acall({})

        assert result.is_error is True
        assert "error" in result.content.lower() or "fail" in result.content.lower()

    @pytest.mark.asyncio
    async def test_tool_output_structure(self, mock_search_tool):
        """Test ToolOutput structure."""
        output = await mock_search_tool.safe_acall('{"query": "test"}')

        assert isinstance(output, ToolOutput)
        assert output.is_error is False
        assert output.content is not None
        assert output.tool_name == "mock_search"


class TestToolMetadata:
    """Test ToolMetadata class."""

    def test_metadata_creation(self):
        """Test creating ToolMetadata."""
        metadata = ToolMetadata(
            name="test_tool",
            description="A test tool",
            fn_schema=None,
        )

        assert metadata.name == "test_tool"
        assert metadata.description == "A test tool"

    def test_metadata_with_schema(self):
        """Test ToolMetadata with Pydantic schema."""
        from pydantic import BaseModel

        class SearchInput(BaseModel):
            query: str
            limit: int = 10

        metadata = ToolMetadata(
            name="search",
            description="Search tool",
            fn_schema=SearchInput,
        )

        assert metadata.fn_schema is SearchInput

    def test_metadata_from_tool(self, mock_search_tool):
        """Test getting metadata from a tool."""
        metadata = mock_search_tool.metadata

        assert metadata.name == "mock_search"
        assert len(metadata.description) > 0
