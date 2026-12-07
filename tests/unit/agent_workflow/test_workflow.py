"""Unit tests for WorkflowCoordinator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel
from strands import Agent

from marie.agent_workflow import (
    AgentWorkflowState,
    AgentWorkflowStatus,
    InMemoryAuditLogger,
    InMemoryCheckpointStore,
    MessageDrivenRoutingPolicy,
    SequentialRoutingPolicy,
    WorkflowCoordinator,
)
from marie.agent_workflow.execution import execute_agent_with_timeout
from marie.executor.agent.config import CoordinationConfig
from tests.agent.reply_model import ReplyModel


class Route(BaseModel):
    next_agent: str
    output: str


@pytest.mark.asyncio
async def test_native_structured_route_executes_each_agent_once() -> None:
    planner = ReplyModel(
        {"name": "Route", "input": {"next_agent": "reviewer", "output": "draft"}}
    )
    reviewer = ReplyModel("approved")
    coordinator = WorkflowCoordinator(
        CoordinationConfig(topology="workflow"),
        agent_factories={
            "planner": lambda: Agent(
                model=planner, structured_output_model=Route, callback_handler=None
            ),
            "reviewer": lambda: Agent(model=reviewer, callback_handler=None),
        },
    )

    result = await coordinator.run(
        [{"role": "user", "content": [{"text": "Review my document"}]}],
        initial_agent="planner",
    )

    assert result.workflow_state.status == AgentWorkflowStatus.COMPLETED
    assert [(step.agent_name, step.output) for step in result.results] == [
        ("planner", {"next_agent": "reviewer", "output": "draft"}),
        ("reviewer", "approved"),
    ]
    assert len(planner.requests) == len(reviewer.requests) == 1


def sdk_result(output: str, next_agent: str | None = None):
    return SimpleNamespace(
        stop_reason="end_turn",
        message={"role": "assistant", "content": [{"text": output}]},
        structured_output=Route(next_agent=next_agent, output=output)
        if next_agent
        else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_reason", "next_agent"), [("tool_use", None), ("max_tokens", "reviewer")]
)
async def test_incomplete_stops_fail(stop_reason: str, next_agent: str | None) -> None:
    response = sdk_result("partial", next_agent)
    response.stop_reason = stop_reason
    agent = AsyncMock(spec=Agent)
    agent.invoke_async.return_value = response

    result = await execute_agent_with_timeout("planner", lambda: agent, [], 1)

    assert result.status == "failed"
    assert result.error == f"Agent stopped with {stop_reason}"


@dataclass
class RoutingMockAgent:
    """Mock agent that returns routing instructions in metadata."""

    name: str = "mock_agent"
    next_receiver: str = "__end__"
    response: str = "mock response"
    delay: float = 0.0
    should_fail: bool = False
    call_count: int = field(default=0, init=False)

    async def invoke_async(self, messages: List[Any], **kwargs) -> Dict[str, Any]:
        self.call_count += 1
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        if self.should_fail:
            raise RuntimeError("Agent failed")
        return sdk_result(f"{self.name}: {self.response}", self.next_receiver)


class TestWorkflowBasicExecution:
    """Tests for basic workflow execution."""

    @pytest.fixture
    def config(self):
        return CoordinationConfig(
            topology="workflow",
            max_steps=20,
            max_retries_per_agent=2,
            timeout=30.0,
        )

    @pytest.fixture
    def coordinator(self, config):
        return WorkflowCoordinator(config)

    @pytest.fixture
    def sample_messages(self):
        return [{"role": "user", "content": [{"text": "Process this document"}]}]

    @pytest.mark.asyncio
    async def test_run_single_agent_terminates(self, coordinator, sample_messages):
        """Test workflow with single agent that terminates."""
        agent = RoutingMockAgent(name="single", next_receiver="__end__")
        coordinator.agent_factories[agent.name] = lambda: agent

        result = await coordinator.run(sample_messages)

        assert result.topology == "workflow"
        assert len(result.results) == 1
        assert result.results[0].agent_name == "single"
        assert agent.call_count == 1

    @pytest.mark.asyncio
    async def test_run_empty_workflow(self, coordinator, sample_messages):
        """Test running workflow with no agents."""
        with pytest.raises(ValueError, match="agent"):
            await coordinator.run(sample_messages)

    @pytest.mark.asyncio
    async def test_unregistered_next_agent_fails_the_checkpoint(
        self, config, sample_messages
    ):
        store = InMemoryCheckpointStore()
        coordinator = WorkflowCoordinator(
            config,
            agent_factories={
                "planner": lambda: RoutingMockAgent(next_receiver="missing")
            },
            checkpoint_store=store,
        )
        with pytest.raises(ValueError, match="missing"):
            await coordinator.run(sample_messages, workflow_id="bad-route")
        state = await store.load("bad-route")
        assert state.status == AgentWorkflowStatus.FAILED
        assert "missing" in state.errors[-1]

    @pytest.mark.asyncio
    async def test_run_sequential_agents(self, coordinator, sample_messages):
        """Test agents execute in sequence via routing."""
        agent1 = RoutingMockAgent(name="planner", next_receiver="executor")
        agent2 = RoutingMockAgent(name="executor", next_receiver="validator")
        agent3 = RoutingMockAgent(name="validator", next_receiver="__end__")

        coordinator.agent_factories[agent1.name] = lambda: agent1
        coordinator.agent_factories[agent2.name] = lambda: agent2
        coordinator.agent_factories[agent3.name] = lambda: agent3

        result = await coordinator.run(
            sample_messages,
            initial_agent="planner",
        )

        assert len(result.results) == 3
        assert result.results[0].agent_name == "planner"
        assert result.results[1].agent_name == "executor"
        assert result.results[2].agent_name == "validator"

    @pytest.mark.asyncio
    async def test_max_steps_limit(self, sample_messages):
        """Test workflow stops at max_steps."""
        config = CoordinationConfig(
            topology="workflow",
            max_steps=3,
        )
        coordinator = WorkflowCoordinator(config)

        # Agent that always routes to itself (infinite loop)
        looping_agent = RoutingMockAgent(name="looper", next_receiver="looper")
        coordinator.agent_factories[looping_agent.name] = lambda: looping_agent

        result = await coordinator.run(
            sample_messages,
            initial_agent="looper",
        )

        # Should stop after max_steps
        assert len(result.results) <= 3


class TestWorkflowRouting:
    """Tests for message-driven routing."""

    @pytest.fixture
    def coordinator(self):
        config = CoordinationConfig(topology="workflow", max_steps=10)
        return WorkflowCoordinator(config)

    @pytest.fixture
    def sample_messages(self):
        return [{"role": "user", "content": [{"text": "Test"}]}]

    @pytest.mark.asyncio
    async def test_routing_end_terminates(self, coordinator, sample_messages):
        """Test __end__ receiver terminates workflow."""
        agent = RoutingMockAgent(name="terminator", next_receiver="__end__")
        coordinator.agent_factories[agent.name] = lambda: agent

        await coordinator.run(sample_messages)

        assert coordinator.state is not None
        assert coordinator.state.is_terminal()

    @pytest.mark.asyncio
    async def test_routing_self_retries(self, coordinator, sample_messages):
        """Test __self__ receiver causes retry."""
        # Agent fails first time, succeeds second
        call_count = 0

        class RetryAgent:
            name = "retrier"

            async def invoke_async(self, messages, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    return sdk_result("retry", "__self__")
                return sdk_result("success", "__end__")

        coordinator.agent_factories[RetryAgent.name] = RetryAgent
        await coordinator.run(sample_messages)

        assert call_count == 2

    @pytest.mark.asyncio
    async def test_routing_direct_agent_name(self, coordinator, sample_messages):
        """Test direct agent name routing."""
        agent1 = RoutingMockAgent(name="first", next_receiver="second")
        agent2 = RoutingMockAgent(name="second", next_receiver="__end__")

        coordinator.agent_factories[agent1.name] = lambda: agent1
        coordinator.agent_factories[agent2.name] = lambda: agent2

        result = await coordinator.run(sample_messages, initial_agent="first")

        assert len(result.results) == 2
        assert result.results[1].agent_name == "second"


class TestWorkflowRetry:
    """Tests for retry logic."""

    @pytest.fixture
    def sample_messages(self):
        return [{"role": "user", "content": [{"text": "Test"}]}]

    @pytest.mark.asyncio
    async def test_retry_on_failure(self, sample_messages):
        """Test agent is retried on failure."""
        config = CoordinationConfig(
            topology="workflow",
            max_retries_per_agent=3,
        )
        coordinator = WorkflowCoordinator(config)

        call_count = 0

        class FailThenSucceed:
            name = "flaky"

            async def invoke_async(self, messages, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count < 3:
                    raise RuntimeError("Temporary failure")
                return sdk_result("flaky: success", "__end__")

        coordinator.agent_factories[FailThenSucceed.name] = FailThenSucceed
        result = await coordinator.run(sample_messages)

        assert call_count == 3
        assert result.results[-1].output["output"] == "flaky: success"

    @pytest.mark.asyncio
    async def test_max_retries_exhausted(self, sample_messages):
        """Test workflow fails after max retries exhausted."""
        config = CoordinationConfig(
            topology="workflow",
            max_retries_per_agent=2,
        )
        coordinator = WorkflowCoordinator(config)

        agent = RoutingMockAgent(name="always_fails", should_fail=True)
        coordinator.agent_factories[agent.name] = lambda: agent

        await coordinator.run(sample_messages)

        # Should have attempted 2 retries
        assert agent.call_count == 2
        assert coordinator.state.status.value == "failed"


class TestWorkflowCheckpointing:
    """Tests for checkpoint/restore functionality."""

    @pytest.fixture
    def sample_messages(self):
        return [{"role": "user", "content": [{"text": "Test"}]}]

    @pytest.mark.asyncio
    async def test_checkpoint_saves_state(self, sample_messages):
        """Test checkpoints are saved during execution."""
        config = CoordinationConfig(topology="workflow")
        store = InMemoryCheckpointStore()
        coordinator = WorkflowCoordinator(config, checkpoint_store=store)

        agent1 = RoutingMockAgent(name="first", next_receiver="second")
        agent2 = RoutingMockAgent(name="second", next_receiver="__end__")
        coordinator.agent_factories[agent1.name] = lambda: agent1
        coordinator.agent_factories[agent2.name] = lambda: agent2

        await coordinator.run(
            sample_messages,
            workflow_id="wf-checkpoint-test",
            initial_agent="first",
        )

        # Checkpoint should exist
        checkpoints = await store.list_checkpoints()
        assert "wf-checkpoint-test" in checkpoints

    @pytest.mark.asyncio
    async def test_restore_from_checkpoint(self, sample_messages):
        """Test workflow can be restored from checkpoint."""
        config = CoordinationConfig(topology="workflow")
        store = InMemoryCheckpointStore()

        # Create and save state
        from marie.agent_workflow.state import create_workflow_state

        state = create_workflow_state(
            goal="Restore test",
            workflow_id="wf-restore",
            initial_agent="second",
        )
        state.step_history = ["first"]  # Simulate first agent completed
        await store.save("wf-restore", state)

        # New coordinator with same store
        coordinator = WorkflowCoordinator(config, checkpoint_store=store)
        agent2 = RoutingMockAgent(name="second", next_receiver="__end__")
        coordinator.agent_factories[agent2.name] = lambda: agent2

        await coordinator.run(
            sample_messages,
            workflow_id="wf-restore",
            restore_checkpoint=True,
        )

        # Should have restored and continued
        assert coordinator.state.workflow_id == "wf-restore"


class TestWorkflowAuditLogging:
    """Tests for audit logging."""

    @pytest.fixture
    def sample_messages(self):
        return [{"role": "user", "content": [{"text": "Test"}]}]

    @pytest.mark.asyncio
    async def test_audit_logs_agent_events(self, sample_messages):
        """Test audit logs agent start/complete events."""
        config = CoordinationConfig(topology="workflow")
        audit_logger = InMemoryAuditLogger()
        coordinator = WorkflowCoordinator(config, audit_logger=audit_logger)

        agent = RoutingMockAgent(name="audited", next_receiver="__end__")
        coordinator.agent_factories[agent.name] = lambda: agent

        await coordinator.run(sample_messages)

        events = await audit_logger.query()
        event_types = [e.event_type.value for e in events]

        assert "agent_started" in event_types
        assert "agent_completed" in event_types
        assert "workflow_completed" in event_types

    @pytest.mark.asyncio
    async def test_audit_and_trace_report_workflow_failure(
        self, sample_messages, monkeypatch
    ):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )
        from opentelemetry.trace import StatusCode

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        monkeypatch.setattr(
            "marie.agent_workflow.workflow.trace_api.get_tracer", provider.get_tracer
        )
        config = CoordinationConfig(
            topology="workflow",
            max_retries_per_agent=1,
        )
        audit_logger = InMemoryAuditLogger()
        coordinator = WorkflowCoordinator(config, audit_logger=audit_logger)

        agent = RoutingMockAgent(name="failing", should_fail=True)
        coordinator.agent_factories[agent.name] = lambda: agent

        result = await coordinator.run(sample_messages)

        events = await audit_logger.query()
        event_types = [e.event_type.value for e in events]

        assert "agent_failed" in event_types
        assert "workflow_completed" not in event_types
        (terminal,) = [
            event for event in events if event.event_type.value == "workflow_failed"
        ]
        assert terminal.details["status"] == "failed"
        assert terminal.details["error"] == result.workflow_state.errors[-1]
        assert terminal.details["total_steps"] == 1
        (span,) = exporter.get_finished_spans()
        assert span.status.status_code is StatusCode.ERROR
        assert span.status.description == result.workflow_state.errors[-1]
        assert span.attributes["marie.workflow_steps"] == 1


class TestRoutingPolicies:
    """Tests for routing policy implementations."""

    def test_sequential_policy_follows_sequence(self):
        """Test SequentialRoutingPolicy follows defined order."""
        policy = SequentialRoutingPolicy(["a", "b", "c"])
        state = AgentWorkflowState()
        available = ["a", "b", "c"]

        # First should be "a"
        result = asyncio.run(policy.select_next_agent(state, available))
        assert result == "a"

        # After "a" completes
        state.step_history = ["a"]
        result = asyncio.run(policy.select_next_agent(state, available))
        assert result == "b"

        # After "b" completes
        state.step_history = ["a", "b"]
        result = asyncio.run(policy.select_next_agent(state, available))
        assert result == "c"

        # After all complete
        state.step_history = ["a", "b", "c"]
        result = asyncio.run(policy.select_next_agent(state, available))
        assert result is None

    def test_message_driven_policy_follows_receiver(self):
        """Test MessageDrivenRoutingPolicy follows message receiver."""
        from marie.agent_workflow.message import create_task_message

        policy = MessageDrivenRoutingPolicy()
        state = AgentWorkflowState()
        available = ["planner", "executor", "validator"]

        # Post message to executor
        state.post_message(create_task_message("planner", "executor", "task"))

        result = asyncio.run(policy.select_next_agent(state, available))
        assert result == "executor"

    def test_message_driven_policy_handles_end(self):
        """Test MessageDrivenRoutingPolicy returns None for __end__."""
        from marie.agent_workflow.message import AgentMessage

        policy = MessageDrivenRoutingPolicy()
        state = AgentWorkflowState()
        available = ["a", "b"]

        state.post_message(
            AgentMessage(
                sender="a",
                receiver="__end__",
            )
        )

        result = asyncio.run(policy.select_next_agent(state, available))
        assert result is None
