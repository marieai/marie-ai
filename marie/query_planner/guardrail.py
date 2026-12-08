"""
Guardrail/Validation node models for query plans.
Supports inline quality evaluation during workflow execution with configurable metrics.
"""

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from marie.query_planner.base import QueryDefinition, QueryTypeRegistry


class GuardrailMetricType(str, Enum):
    """Types of guardrail metrics for quality evaluation"""

    FAITHFULNESS = "faithfulness"  # RAG faithfulness score
    RELEVANCE = "relevance"  # Query-response relevance
    JSON_SCHEMA = "json_schema"  # JSON schema validation
    REGEX_MATCH = "regex_match"  # Pattern matching
    LENGTH_CHECK = "length_check"  # Min/max length validation
    CONTAINS_KEYWORDS = "contains_keywords"  # Keyword presence check
    LLM_JUDGE = "llm_judge"  # LLM-as-judge evaluation
    EXECUTOR = "executor"  # Custom Python function via executor


class GuardrailMetric(BaseModel):
    """
    Single metric configuration for guardrail evaluation.

    Examples:
        # JSON Schema validation
        GuardrailMetric(
            type=GuardrailMetricType.JSON_SCHEMA,
            name="Output Schema",
            threshold=1.0,
            params={"schema": {"type": "object", "required": ["name", "value"]}}
        )

        # Regex pattern matching
        GuardrailMetric(
            type=GuardrailMetricType.REGEX_MATCH,
            name="No PII",
            threshold=1.0,
            params={"pattern": "^(?!.*\\d{3}-\\d{2}-\\d{4}).*$"}
        )

        # Length check
        GuardrailMetric(
            type=GuardrailMetricType.LENGTH_CHECK,
            name="Response Length",
            threshold=0.5,
            params={"min": 10, "max": 1000}
        )

        # Custom executor evaluation
        GuardrailMetric(
            type=GuardrailMetricType.EXECUTOR,
            name="PII Check",
            threshold=1.0,
            params={
                "endpoint": "guardrail_executor://evaluate",
                "function": "check_no_pii",
                "config": {}
            }
        )
    """

    type: GuardrailMetricType = Field(..., description="Type of metric evaluation")

    name: str = Field(..., description="Human-readable name for this metric")

    weight: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Weight for aggregate score calculation",
    )

    threshold: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Pass threshold (0-1). Metric passes if score >= threshold",
    )

    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Type-specific parameters for the metric evaluation",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, v):
        """Validate metric name is not empty"""
        if not v or not v.strip():
            raise ValueError("Metric name cannot be empty")
        return v.strip()


class GuardrailResult(BaseModel):
    """Result from a single metric evaluation"""

    metric_name: str = Field(..., description="Name of the evaluated metric")

    passed: bool = Field(
        ..., description="Whether the metric passed (score >= threshold)"
    )

    score: float = Field(
        ..., ge=0.0, le=1.0, description="Numeric score between 0.0 and 1.0"
    )

    feedback: Optional[str] = Field(
        None, description="Explanation or reasoning for the score"
    )

    execution_time_ms: float = Field(
        default=0.0, ge=0.0, description="Time taken to evaluate this metric in ms"
    )


class GuardrailAggregationMode(str, Enum):
    """How to aggregate multiple metric results"""

    ALL = "all"
    ANY = "any"
    WEIGHTED_AVERAGE = "weighted_average"


Sha256Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class ProcedureTextCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sourceId: str = Field(min_length=1, max_length=1024)
    itemId: str = Field(min_length=1, max_length=1024)
    sectionId: Sha256Digest
    indexedDagId: UUID
    sourceDigest: Sha256Digest


class ProcedureReference(BaseModel):
    """Versioned KB text passage cited by the author of a guardrail."""

    model_config = ConfigDict(extra="forbid")

    tenantId: UUID
    indexId: UUID
    citation: ProcedureTextCitation


class GuardrailExecutionSpec(BaseModel):
    upstream_node_ids: List[str] = Field(default_factory=list)
    input_source: str = ""
    context_source: Optional[str] = None
    query_source: Optional[str] = None
    metrics: List[GuardrailMetric] = Field(default_factory=list)
    aggregation_mode: GuardrailAggregationMode = GuardrailAggregationMode.ALL
    pass_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    fail_fast: bool = False
    include_feedback: bool = True
    evaluation_timeout: int = Field(default=30, ge=1, le=300)
    params: Dict[str, Any] = Field(default_factory=dict)
    procedure_reference: ProcedureReference | None = None

    def rule_digest(self) -> str:
        """Fingerprint the validated execution spec, including defaults and citation."""
        encoded = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class GuardrailReportAsset(BaseModel):
    asset_key: str = Field(..., min_length=1, max_length=255)
    asset_version: str = Field(..., min_length=1, max_length=100)
    partition_key: Optional[str] = Field(default=None, max_length=255)


class GuardrailRouteMetadata(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    schema_version: Literal["marie.route-decision/v1"] = Field(
        default="marie.route-decision/v1",
        alias="schema",
    )
    node_type: Literal["GUARDRAIL"] = "GUARDRAIL"
    outcome: Literal["VALID", "INVALID"]
    selected_path_ids: List[Literal["pass", "fail"]]
    report_asset: GuardrailReportAsset
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("selected_path_ids")
    @classmethod
    def validate_selected_path(
        cls, value: List[Literal["pass", "fail"]]
    ) -> List[Literal["pass", "fail"]]:
        if len(value) != 1:
            raise ValueError("GUARDRAIL must select exactly one path")
        return value

    @model_validator(mode="after")
    def validate_outcome_path(self) -> "GuardrailRouteMetadata":
        expected_path = "pass" if self.outcome == "VALID" else "fail"
        if self.selected_path_ids != [expected_path]:
            raise ValueError(
                f"Guardrail outcome {self.outcome} must select '{expected_path}'"
            )
        return self


class GuardrailEvaluationReport(BaseModel):
    rule_digest: Sha256Digest | None = None
    procedure_reference: ProcedureReference | None = None
    overall_passed: bool
    overall_score: float = Field(..., ge=0.0, le=1.0)
    individual_results: List[GuardrailResult] = Field(default_factory=list)
    outcome: Literal["VALID", "INVALID"]
    total_execution_time_ms: float = Field(default=0.0, ge=0.0)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class GuardrailEvaluationResult(BaseModel):
    """Aggregate result from all guardrail metrics"""

    overall_passed: bool = Field(
        ..., description="Whether the guardrail check passed overall"
    )

    overall_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Aggregate score based on aggregation mode",
    )

    individual_results: List[GuardrailResult] = Field(
        default_factory=list, description="Results from each individual metric"
    )

    selected_path_id: str = Field(..., description="Selected path ID: 'pass' or 'fail'")

    active_target_nodes: List[str] = Field(
        default_factory=list,
        description="Node IDs to activate (remain in CREATED state)",
    )

    skipped_target_nodes: List[str] = Field(
        default_factory=list, description="Node IDs to mark as SKIPPED"
    )

    total_execution_time_ms: float = Field(
        default=0.0, ge=0.0, description="Total evaluation time in ms"
    )

    error: Optional[str] = Field(None, description="Error message if evaluation failed")


class GuardrailPath(BaseModel):
    """
    Defines pass or fail path with target nodes.
    Follows the same pattern as BranchPath for consistency.
    """

    path_id: str = Field(
        ...,
        pattern="^(pass|fail)$",
        description="Path identifier: 'pass' or 'fail'",
    )

    target_node_ids: List[str] = Field(
        default_factory=list,
        description="Node IDs to activate if this path is selected",
    )

    description: Optional[str] = Field(
        None, description="Human-readable description of this path"
    )


@QueryTypeRegistry.register("GUARDRAIL")
class GuardrailQueryDefinition(QueryDefinition):
    """
    GUARDRAIL node - inline quality validation during workflow execution.

    Execution flow:
    1. The scheduler dispatches the node to the guardrail executor
    2. The executor resolves inputs and evaluates configured metrics
    3. The executor writes a report asset with a VALID or INVALID outcome
    4. The scheduler validates the asset and records branch metadata
    5. Based on pass/fail:
       - Selected path target nodes remain CREATED (ready to execute)
       - Non-selected path target nodes marked SKIPPED
    6. Cascade skip to descendants of skipped nodes

    Example:
        GuardrailQueryDefinition(
            input_source="$.nodes.llm_node.output",
            metrics=[
                GuardrailMetric(
                    type=GuardrailMetricType.LENGTH_CHECK,
                    name="Response Length",
                    threshold=0.5,
                    params={"min": 10, "max": 1000}
                ),
                GuardrailMetric(
                    type=GuardrailMetricType.REGEX_MATCH,
                    name="No SSN",
                    threshold=1.0,
                    params={"pattern": "^(?!.*\\d{3}-\\d{2}-\\d{4}).*$"}
                )
            ],
            aggregation_mode=GuardrailAggregationMode.ALL,
            pass_threshold=0.8,
            paths=[
                GuardrailPath(
                    path_id="pass",
                    target_node_ids=["success_node"],
                    description="Validation passed"
                ),
                GuardrailPath(
                    path_id="fail",
                    target_node_ids=["error_node"],
                    description="Validation failed"
                )
            ]
        )
    """

    method: str = "GUARDRAIL"
    endpoint: str = "guardrail_executor://evaluate"

    # What to evaluate
    input_source: str = Field(
        default="",
        description="JSONPath expression to the data to evaluate (e.g., '$.nodes.llm_node.output')",
    )

    context_source: Optional[str] = Field(
        None,
        description="JSONPath expression to context data (for RAG metrics like faithfulness)",
    )

    query_source: Optional[str] = Field(
        None,
        description="JSONPath expression to original query (for relevance metrics)",
    )

    # Metrics to run
    metrics: List[GuardrailMetric] = Field(
        default_factory=list,
        description="List of metrics to evaluate",
    )

    # Aggregation
    aggregation_mode: GuardrailAggregationMode = Field(
        default=GuardrailAggregationMode.ALL,
        description="How to aggregate multiple metric results",
    )

    pass_threshold: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Threshold for weighted_average aggregation mode",
    )

    # Paths (matches BRANCH pattern)
    paths: List[GuardrailPath] = Field(
        default_factory=lambda: [
            GuardrailPath(
                path_id="pass", target_node_ids=[], description="Validation passed"
            ),
            GuardrailPath(
                path_id="fail", target_node_ids=[], description="Validation failed"
            ),
        ],
        description="Pass and fail paths with target nodes",
    )

    # Options
    fail_fast: bool = Field(
        default=False,
        description="Stop evaluation on first metric failure",
    )

    include_feedback: bool = Field(
        default=True,
        description="Include detailed feedback in results",
    )

    evaluation_timeout: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Maximum seconds for evaluation (1-300)",
    )

    params: dict = Field(default_factory=dict)
    procedure_reference: ProcedureReference | None = None

    @field_validator("paths")
    @classmethod
    def validate_paths(cls, v):
        """Validate that exactly pass and fail paths are defined"""
        if len(v) != 2:
            raise ValueError("GUARDRAIL must have exactly 2 paths (pass and fail)")

        path_ids = {p.path_id for p in v}
        if path_ids != {"pass", "fail"}:
            raise ValueError("GUARDRAIL paths must be 'pass' and 'fail'")

        return v

    def get_pass_path(self) -> Optional[GuardrailPath]:
        """Get the pass path configuration"""
        for path in self.paths:
            if path.path_id == "pass":
                return path
        return None

    def get_fail_path(self) -> Optional[GuardrailPath]:
        """Get the fail path configuration"""
        for path in self.paths:
            if path.path_id == "fail":
                return path
        return None

    def execution_spec(self, upstream_node_ids: List[str]) -> GuardrailExecutionSpec:
        return GuardrailExecutionSpec(
            upstream_node_ids=upstream_node_ids,
            input_source=self.input_source,
            context_source=self.context_source,
            query_source=self.query_source,
            metrics=self.metrics,
            aggregation_mode=self.aggregation_mode,
            pass_threshold=self.pass_threshold,
            fail_fast=self.fail_fast,
            include_feedback=self.include_feedback,
            evaluation_timeout=self.evaluation_timeout,
            params=self.params,
            procedure_reference=self.procedure_reference,
        )
