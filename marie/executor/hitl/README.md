# Scheduled human review

An approval or correction node creates an assigned request in the Marie Studio inbox. The scheduler keeps the node active until its registered executor observes a valid Studio response. The request ID and initial deadline survive re-dispatch and attempt recovery. Each poll releases its database connection before waiting. Pending reviews occupy one worker slot each. An operator reset starts a new review generation. Cancellation, failure, expiry, reset and deletion close any open inbox request for the previous job generation. Completed votes remain available for audit.

## Worker registration

| Planner method | Registered deployment | Worker class | Endpoint |
| --- | --- | --- | --- |
| `HITL_APPROVAL` | `hitl_approval_executor` | `marie.executor.hitl.HitlApprovalExecutor` | `/hitl/approval` |
| `HITL_CORRECTION` | `hitl_correction_executor` | `marie.executor.hitl.HitlCorrectionExecutor` | `/hitl/correction` |
| `HITL_ROUTER` | `hitl_router_executor` | `marie.executor.hitl.HitlRouterExecutor` | `/hitl/router` |

Configure approval and correction workers to access the PostgreSQL database shared by Marie Studio and the scheduler. Pass the existing worker `db_config` (host, port, database, user, password) through deployment configuration, or configure `DATABASE_URL`. The workers use the ordinary `marie_scheduler.job` and `job_attempt`, the platform tenant registry, and the Studio migrations for `marie_studio.organization_membership`, `hitl_request` and `hitl_response`. Schema revision 112 installs the scheduler transition and deletion triggers. Grant the role that updates or deletes scheduler jobs permission to read the Studio request identity and update its status and updated_at columns. The trigger also works when Studio is installed after the scheduler. The confidence router evaluates its typed policy in memory.

A scheduled gate requires an organization and tenant authenticated at job admission. At dispatch the executor checks the active job, node, DAG, lease owner, attempt and mapped endpoint. It loads the policy from the persisted node. Assign people with `assigned_to.user_ids` (Studio user UUIDs) or `assigned_to.roles` (Studio organization roles). Role assignments expand to active users in that organization when the request is created. A completed response must match the assigned user's Studio audit row and current membership.

## Planner examples

```python
from marie.query_planner.hitl import HitlApprovalQueryDefinition, HitlCorrectionQueryDefinition

approval = HitlApprovalQueryDefinition(
    title="Approve the delivery date",
    assigned_to={"user_ids": [reviewer_id]},
    params={"context_data": {"delivery_date": "2027-01-10"}},
)
correction = HitlCorrectionQueryDefinition(
    title="Correct the delivery date",
    correction_type="structured",
    fields=[{"key": "delivery_date", "label": "Delivery date", "type": "date"}],
    assigned_to={"roles": ["admin"]},
    params={"original_data": {"delivery_date": "2027-01-10"}},
)
```

To use an upstream result, set `input_source="$.execution_results.*.proposal"` on a gate with a single completed parent that returns a `proposal` object. The executor presents that object to the reviewer and retains it with the request. The lookup uses direct dependencies from the persisted job and checks the parent DAG, queue and authenticated scope. Explicit `params.context_data` or `params.original_data` takes precedence when populated.

A positive binary response produces `{"review_id": "...", "decision": "approve"}` in the completed job output. A correction yields `review_id` and `corrected_data`, with unchanged original fields retained. Configure `assigned_to.require_all_approval` to require a response from every assigned user. Rejection, cancellation, timeout and invalid evidence fail the node and keep successor effects gated. An enabled confidence-based automatic policy records its decision and marks the result as automatic. The Studio review form supports binary decisions, single-choice, multi-choice, ranked approvals and edited correction fields. Choice-based approvals return the selected option values.

A `HITL_ROUTER` computes `routing_decision` as `auto_approve`, `human_review`, or `reject`. Wire its output into a `SWITCH` and put each branch's first task in the appropriate case. A switch with the router as its single parent can read `$.execution_results.*.routing_decision`. See the registered `mock_hitl_router` and `mock_hitl_complete_workflow` planners for complete graphs.

The CloudEvents human-review target creates Studio inbox requests asynchronously for completed producing jobs. Scheduled review nodes use the active scheduler lease for their own request and consume the matching Studio response.
