---
sidebar_position: 9
---

# Human-in-the-loop workflow nodes

Use a typed human-review node when a workflow must wait for an assigned reviewer before a dependent task can run. Reviewers work in the Marie Studio HITL inbox. The scheduler records the approved or corrected output on the job, so a downstream switch can use it in the same DAG.

## Request an approval

Register `marie.executor.hitl.HitlApprovalExecutor` under `hitl_approval_executor`. The planner maps an approval definition to `hitl_approval_executor://hitl/approval`.

```python
from marie.query_planner import Query, QueryType
from marie.query_planner.hitl import HitlApprovalQueryDefinition

approval = Query(
    task_id=approval_id,
    query_str="Approve the proposed delivery date",
    node_type=QueryType.COMPUTE,
    dependencies=[draft_id],
    definition=HitlApprovalQueryDefinition(
        title="Approve the proposed delivery date",
        assigned_to={"user_ids": [reviewer_id]},
        timeout={"enabled": True, "duration_seconds": 3600, "strategy": "fail"},
        params={"context_data": {"proposed_date": "2027-01-10"}},
    ),
)
```

Use the reviewer's Studio user UUID. An `assigned_to.roles` list can instead name Studio organization roles such as `admin`. The executor resolves roles against active membership in the admitted organization. To require every assigned reviewer to respond, set `assigned_to.require_all_approval` to `True`.

An affirmative binary response completes the job with `review_id` and `decision: "approve"`. Make an effect task depend on this job to gate the effect. Rejection, expiry, cancellation, missing assignment or invalid response evidence fail the job. The review panel supports binary, single-choice, multi-choice and ranked approvals. The completed job includes the selected option values for a choice-based policy. An explicit confidence-based automatic approval is recorded separately through `auto_approved`.

## Collect a correction

Register `marie.executor.hitl.HitlCorrectionExecutor` under `hitl_correction_executor`. A correction displays the original fields and their optional confidence scores. Studio submits the edited fields and the executor merges them into the original data.

```python
from marie.query_planner.hitl import HitlCorrectionQueryDefinition

correct = HitlCorrectionQueryDefinition(
    title="Verify delivery details",
    assigned_to={"roles": ["admin"]},
    correction_type="structured",
    fields=[
        {"key": "delivery_date", "label": "Delivery date", "type": "date"},
        {"key": "city", "label": "City", "type": "text"},
    ],
    params={
        "original_data": {"delivery_date": "2027-01-10", "city": "Austin"},
        "field_confidences": {"delivery_date": 0.76, "city": 0.99},
    },
)
```

The completed job contains `review_id` and `corrected_data`. The decision checks the Studio response row, its user, the current organization membership, the request summary and the original assignment.

## Display part of a completed parent result

When the review data comes from an upstream worker, set the approval or correction definition's `input_source` to a JSONPath selecting one object. For example, `input_source="$.execution_results.*.proposal"` with one parent that returns `{"proposal": {"city": "Austin"}, "notes": "..."}` presents `{"city": "Austin"}`. Reviewers see that object in the approval context or correction form. The shared review request retains it for audit. A retry verifies that its projected input still matches the original request.

The executor resolves the projection from completed direct dependencies in the same DAG, queue and authenticated scope. An empty, missing or ambiguous projection fails the gate. Explicit `params.context_data` or `params.original_data` takes precedence when populated.

## Route by confidence

Register `marie.executor.hitl.HitlRouterExecutor` under `hitl_router_executor`. Its result gives the confidence and one of three routing decisions. Connect a scheduler `SWITCH` immediately after the router, then make each case's first task depend on the switch.

```python
from marie.query_planner.branching import SwitchQueryDefinition
from marie.query_planner.hitl import HitlRouterQueryDefinition

router = HitlRouterQueryDefinition(
    auto_approve_threshold=0.95,
    human_review_threshold=0.70,
    below_threshold_action="reject",
    params={"confidence": 0.84},
)
select_path = SwitchQueryDefinition(
    switch_field="$.execution_results.*.routing_decision",
    cases={
        "auto_approve": [process_id],
        "human_review": [approval_id],
        "reject": [record_rejection_id],
    },
)
```

Here the switch has one parent and selects `human_review`. A missing confidence score also selects human review. A matching `always_review_if` rule can force review at any confidence. Ordinary dependency edges alone only express completion. The switch marks unselected case paths as skipped.

## Storage and recovery

Approval and correction use the scheduler PostgreSQL database. Set `db_config` on each worker with `host`, `port`, `database`, `user`, and `password` from deployment configuration. Workers also accept `DATABASE_URL` or the gateway deployment settings `DATABASE_HOST`, `DATABASE_PORT`, `DATABASE_NAME`, `DATABASE_USER` and `DATABASE_PASSWORD`.

The gateway binds an organization at admission. Each poll checks the active scheduler job and attempt, the lease owner, mapped route and organization. The inbox uses `marie_runtime.hitl_request` and `marie_runtime.hitl_response` installed by the scheduler. The request ID is stable across retries of the same job generation. Cancellation, failure, expiry or deletion closes its pending inbox item. An operator reset starts a new generation and requires a new decision, while earlier responses remain in the audit trail. A stale attempt cannot consume a decision. Pending reviews occupy a worker slot, with no database connection held during the polling interval. The invoice agent can release its slot for review by persisting its interrupted tool call. [Suspend and resume an executor](../getting-started/job-management/checkpointed-waits.md) · [Run a reviewed invoice agent in Firecracker](./invoice-sandbox.md)

A CloudEvents `human_review` target uses the same runtime review queue. It accepts an authorized event for a completed producing job and returns a review receipt asynchronously. A typed workflow gate stays active until its own review has a valid outcome.

For signed waitpoint links, configure `HITL_WAITPOINT_SECRET` or `JWT_ACCESS_SECRET` on Studio. The signed-in panel and waitpoint both submit through the same completion service. Configure `organization_id` on the gateway credential for ordinary scheduled reviews. [Gateway authentication](https://github.com/marieai/marie-ai/blob/375fd37722a28083dd104b0ec0bc3dca34d61eeb/docs/gateway-authentication.md)

## Observe reviews

With OpenTelemetry enabled, `marie_process_request_seconds` measures executor calls by `executor_endpoint`, including `/hitl/approval` and `/hitl/correction`. For CloudEvents review targets, `event_bus_delivery_attempts` with `target_type=human_review` includes retries. Studio's organization-scoped daily report computes review counts and response-time percentiles from the review records.

To send final decisions from a CloudEvents `human_review` target to OTLP logs, register an organization messaging destination with transport `otel` on a fabric with that transport enabled. Subscribe to type `ai.marie.review.completed.v1` and source `urn:marie:review:<organization UUID>`. Use this input mapping on the subscription target to export the decision:

```json
{
  "id": "decision",
  "type": "messaging",
  "binding": "review-otel",
  "input_paths": {"decision": "$.data.decision"},
  "input_template": {"decision": "<decision>"}
}
```

Set `binding` to the registered destination's alias. The resulting log has `event.type=ai.marie.review.completed.v1` and `payload.decision=approve` or `reject`. [Messaging destination setup](https://github.com/marieai/marie-ai/blob/375fd37722a28083dd104b0ec0bc3dca34d61eeb/docs/event-bus-targets.md#messaging-destinations)
