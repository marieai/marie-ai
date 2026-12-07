"""Checkpointed workflow step and summary records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from marie.agent_workflow.state import AgentWorkflowState


@dataclass
class WorkflowStepResult:
    """Result from a single agent execution within coordination."""

    agent_name: str
    output: Any
    messages: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "completed"
    error: Optional[str] = None
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_success(self) -> bool:
        return self.status == "completed" and self.error is None


@dataclass
class WorkflowResult:
    """Result from coordinated multi-agent execution."""

    results: List[WorkflowStepResult]
    merged_output: Any
    topology: str
    merge_strategy: str
    total_duration_ms: float
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    workflow_state: Optional["AgentWorkflowState"] = None

    @property
    def success_count(self) -> int:
        return sum(1 for r in self.results if r.is_success)

    @property
    def failure_count(self) -> int:
        return len(self.results) - self.success_count

    @property
    def all_succeeded(self) -> bool:
        return self.failure_count == 0
