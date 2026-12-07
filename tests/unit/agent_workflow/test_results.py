"""Unit tests for workflow step results and merge strategies."""

from __future__ import annotations

import pytest

from marie.agent_workflow.results import (
    WorkflowResult,
    WorkflowStepResult,
)
from marie.executor.agent.config import CoordinationConfig


class TestWorkflowStepResult:
    """Tests for WorkflowStepResult dataclass."""

    def test_successful_result(self):
        """Test creating a successful agent result."""
        result = WorkflowStepResult(
            agent_name="test_agent",
            output="test output",
            status="completed",
        )
        assert result.agent_name == "test_agent"
        assert result.output == "test output"
        assert result.is_success is True
        assert result.error is None

    def test_failed_result(self):
        """Test creating a failed agent result."""
        result = WorkflowStepResult(
            agent_name="failed_agent",
            output=None,
            status="failed",
            error="Something went wrong",
        )
        assert result.is_success is False
        assert result.error == "Something went wrong"

    def test_timeout_result(self):
        """Test timeout result is not success."""
        result = WorkflowStepResult(
            agent_name="slow_agent",
            output=None,
            status="timeout",
            error="Timeout after 30s",
        )
        assert result.is_success is False
        assert "timeout" in result.status.lower()

    def test_result_with_metadata(self):
        """Test result with metadata."""
        result = WorkflowStepResult(
            agent_name="meta_agent",
            output="result",
            metadata={"confidence": 0.95, "tokens": 100},
        )
        assert result.metadata["confidence"] == 0.95
        assert result.metadata["tokens"] == 100

    def test_result_with_duration(self):
        """Test result tracks duration."""
        result = WorkflowStepResult(
            agent_name="timed_agent",
            output="result",
            duration_ms=150.5,
        )
        assert result.duration_ms == 150.5


class TestWorkflowResult:
    """Tests for WorkflowResult dataclass."""

    def test_all_succeeded(self):
        """Test all_succeeded property with all successful results."""
        results = [
            WorkflowStepResult(agent_name=f"agent_{i}", output=f"output_{i}")
            for i in range(3)
        ]
        coord_result = WorkflowResult(
            results=results,
            merged_output={"outputs": ["output_0", "output_1", "output_2"]},
            topology="parallel",
            merge_strategy="aggregate",
            total_duration_ms=100.0,
        )
        assert coord_result.all_succeeded is True
        assert coord_result.success_count == 3
        assert coord_result.failure_count == 0

    def test_partial_failure(self):
        """Test with some failed results."""
        results = [
            WorkflowStepResult(agent_name="success", output="ok"),
            WorkflowStepResult(
                agent_name="failure", output=None, status="failed", error="err"
            ),
            WorkflowStepResult(
                agent_name="timeout", output=None, status="timeout", error="to"
            ),
        ]
        coord_result = WorkflowResult(
            results=results,
            merged_output=None,
            topology="parallel",
            merge_strategy="aggregate",
            total_duration_ms=200.0,
        )
        assert coord_result.all_succeeded is False
        assert coord_result.success_count == 1
        assert coord_result.failure_count == 2

    def test_empty_results(self):
        """Test with no results."""
        coord_result = WorkflowResult(
            results=[],
            merged_output=None,
            topology="parallel",
            merge_strategy="aggregate",
            total_duration_ms=0.0,
        )
        assert coord_result.all_succeeded is True
        assert coord_result.success_count == 0
        assert coord_result.failure_count == 0

    def test_timestamps(self):
        """Test timestamps are set."""
        coord_result = WorkflowResult(
            results=[],
            merged_output=None,
            topology="sequential",
            merge_strategy="first_wins",
            total_duration_ms=50.0,
        )
        assert coord_result.started_at is not None


class TestMergeStrategies:
    """Tests for merge strategy implementations."""

    @pytest.fixture
    def mock_coordinator(self):
        """Create a concrete coordinator for testing merges."""
        from marie.agent_workflow import WorkflowCoordinator

        return WorkflowCoordinator(CoordinationConfig(topology="workflow"))

    def test_merge_aggregate(self, mock_coordinator):
        """Test aggregate merge strategy."""
        results = [
            WorkflowStepResult(agent_name="a1", output="output_1"),
            WorkflowStepResult(agent_name="a2", output="output_2"),
        ]
        mock_coordinator.config.merge_strategy = "aggregate"
        merged = mock_coordinator._merge_results(results)

        assert "outputs" in merged
        assert "output_1" in merged["outputs"]
        assert "output_2" in merged["outputs"]
        assert "a1" in merged["agents"]
        assert "a2" in merged["agents"]

    def test_merge_first_wins(self, mock_coordinator):
        """Test first_wins merge strategy."""
        results = [
            WorkflowStepResult(agent_name="first", output="first_output"),
            WorkflowStepResult(agent_name="second", output="second_output"),
        ]
        mock_coordinator.config.merge_strategy = "first_wins"
        merged = mock_coordinator._merge_results(results)

        assert merged == "first_output"

    def test_merge_vote_majority(self, mock_coordinator):
        """Test vote merge strategy with clear majority."""
        results = [
            WorkflowStepResult(agent_name="a1", output="winner"),
            WorkflowStepResult(agent_name="a2", output="winner"),
            WorkflowStepResult(agent_name="a3", output="loser"),
        ]
        mock_coordinator.config.merge_strategy = "vote"
        merged = mock_coordinator._merge_results(results)

        assert merged == "winner"

    def test_merge_vote_tie(self, mock_coordinator):
        """Test vote merge strategy with tie (first most common wins)."""
        results = [
            WorkflowStepResult(agent_name="a1", output="option_a"),
            WorkflowStepResult(agent_name="a2", output="option_b"),
        ]
        mock_coordinator.config.merge_strategy = "vote"
        merged = mock_coordinator._merge_results(results)

        # Either is valid in a tie
        assert merged in ["option_a", "option_b"]

    def test_merge_best_score(self, mock_coordinator):
        """Test best_score merge strategy."""
        results = [
            WorkflowStepResult(
                agent_name="low",
                output="low_conf",
                metadata={"confidence": 0.3},
            ),
            WorkflowStepResult(
                agent_name="high",
                output="high_conf",
                metadata={"confidence": 0.95},
            ),
            WorkflowStepResult(
                agent_name="medium",
                output="med_conf",
                metadata={"confidence": 0.6},
            ),
        ]
        mock_coordinator.config.merge_strategy = "best_score"
        merged = mock_coordinator._merge_results(results)

        assert merged == "high_conf"

    def test_merge_empty_results(self, mock_coordinator):
        """Test merge with no results."""
        merged = mock_coordinator._merge_results([])
        assert merged is None

    def test_merge_only_failures(self, mock_coordinator):
        """Test merge when all results failed."""
        results = [
            WorkflowStepResult(
                agent_name="f1", output=None, status="failed", error="err1"
            ),
            WorkflowStepResult(
                agent_name="f2", output=None, status="failed", error="err2"
            ),
        ]
        merged = mock_coordinator._merge_results(results)
        assert merged is None
