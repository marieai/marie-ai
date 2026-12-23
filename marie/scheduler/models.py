from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, PrivateAttr
from uuid_extensions import uuid7str

from marie.messaging.publisher import JobEventScope
from marie.scheduler.llm_routing import TrustedRoutingContext, TrustedRoutingOverride
from marie.scheduler.state import WorkState


# https://cs.android.com/androidx/platform/frameworks/support/+/androidx-main:work/work-runtime/src/main/java/androidx/work/WorkInfo.kt
class WorkInfo(BaseModel):
    # Reconciliation observation: acquisition owner and local monotonic expiry.
    _observed_acquisition_lease: tuple[str, float] | None = PrivateAttr(default=None)
    # Set only by trusted admission code; excluded from wire requests and serialized separately by the repository.
    _organization_id: UUID | None = PrivateAttr(default=None)
    _agent_thread_id: UUID | None = PrivateAttr(default=None)
    _job_event_scope: JobEventScope | None = PrivateAttr(default=None)
    _job_event_depth: int = PrivateAttr(default=0)
    _publish_accepted_event: bool = PrivateAttr(default=False)
    _event_plan: Any = PrivateAttr(default=None)
    _event_approval: tuple[str, str, str, str, int, str] | None = PrivateAttr(
        default=None
    )
    _event_delivery: tuple[str, str] | None = PrivateAttr(default=None)

    id: str = Field(default_factory=lambda: uuid7str())
    dag_id: Optional[str] = None  # dag_id is used to group multiple jobs
    name: str
    priority: int = 0  # operator-assigned manual priority; SLA urgency is computed at scheduling time
    data: Dict[str, Any]
    state: WorkState
    retry_limit: int
    retry_delay: int
    retry_backoff: bool
    start_after: datetime
    expire_in_seconds: int
    keep_until: datetime
    policy: Optional[str] = None
    dependencies: Optional[list[str]] = None
    job_level: int = 0
    soft_sla: Optional[datetime] = None
    hard_sla: Optional[datetime] = None
    run_owner: Optional[str] = None
    run_attempt_id: Optional[str] = None
    branch_metadata: Optional[Dict[str, Any]] = None
    routing_context: TrustedRoutingContext | None = Field(default=None, exclude=True)
    routing_fabric_group_id: str | None = Field(default=None, exclude=True)
    routing_request_source: str | None = Field(default=None, exclude=True)
    routing_override: TrustedRoutingOverride | None = Field(default=None, exclude=True)


class JobSubmissionModel(BaseModel):
    action_type: str
    command: str
    action: str
    name: str
    metadata: Dict[str, Any]


@dataclass(frozen=True)
class OwnedRunLease:
    id: str
    dag_id: str | None
    run_owner: str
    run_attempt_id: str
    entrypoint: str | None


@dataclass(frozen=True)
class RecoveredRunLease:
    id: str
    name: str
    previous_state: str
    recovered_state: Literal["retry", "failed", "completed"]
    dag_id: str | None
    retry_count: int
    retry_limit: int
    start_after: datetime | None
    previous_run_owner: str
    previous_run_attempt_id: str
    reason_code: str = "RUN_LEASE_EXPIRED"


class ExistingWorkPolicy(Enum):
    ALLOW_ALL = "allow_all"  # allow all submissions
    REJECT_ALL = "reject_all"  # reject all submissions
    REPLACE = "replace"  # replace existing submission that is not in terminal state
    ALLOW_DUPLICATE = "allow_duplicate"  # allow duplicate submissions
    REJECT_DUPLICATE = "reject_duplicate"  # reject duplicate submissions

    @staticmethod
    def create(value: str, default_policy: "ExistingWorkPolicy" = REJECT_DUPLICATE):
        if not value or value.upper() == "DEFAULT":
            return (
                ExistingWorkPolicy[default_policy.upper()]
                if isinstance(default_policy, str)
                else default_policy
            )

        try:
            return ExistingWorkPolicy[value.upper()]
        except KeyError:
            raise ValueError(f"Invalid value {value} for ExistingWorkPolicy")


class BackoffPolicyType(Enum):
    EXPONENTIAL_BACKOFF = "EXPONENTIAL_BACKOFF"
    FIXED_BACKOFF = "FIXED_BACKOFF"

    @staticmethod
    def create(value: str):
        if value.upper() not in BackoffPolicyType.__members__:
            raise ValueError(f"Invalid value {value} for BackoffPolicyType")
        return BackoffPolicyType[value.upper()]


class RetryPolicy:
    DEFAULT_USER_RETRY_LIMIT = 2
    DEFAULT_USER_RETRY_DELAY = 2
    DEFAULT_TIMEOUT_RETRY_LIMIT = 3
    DEFAULT_RETRY_BACKOFF = True

    def __init__(self, retry_limit: int, retry_delay: int, retry_backoff: bool):
        self.retry_limit = retry_limit
        self.retry_delay = retry_delay
        self.retry_backoff = retry_backoff


DEFAULT_RETRY_POLICY = RetryPolicy(
    retry_limit=RetryPolicy.DEFAULT_USER_RETRY_LIMIT,
    retry_delay=RetryPolicy.DEFAULT_USER_RETRY_DELAY,
    retry_backoff=RetryPolicy.DEFAULT_RETRY_BACKOFF,
)
