# Design review of overnight invoice approval

The review covers the proposed Firecracker scheduler profile in the separate Strands migration worktree. It follows the [inline execution review](2026-12-03-agent-executor-firecracker-review.md). The acceptance case is a tool call that waits overnight, survives service restart, and resumes under a different worker.

## First Claude CLI review and repository checks

| Finding | Design decision |
| --- | --- |
| The database and Python state enums have no parked state. Admission, expiry, retry accounting and DAG status each have their own predicates. | Introduce explicit waiting and ready states, separate activation for continuations and an ordered rollout across global readers. Claude suggested a parked flag on an existing state. That would require every consumer to inspect the flag to distinguish a live lease or runnable job from a parked one. |
| The reviewed executor treats an unhandled interrupt as failure. Both worker completion paths write terminal status. Lease renewal follows job-manager status. | Add a distinct suspended outcome end to end. Close the origin attempt atomically, release its slot once and preserve its identity for durable VM cleanup. |
| Existing API-key auth cannot identify the human, and the existing HITL response does not bind a subject to an immutable proposal. | Require verified end-user identity, authoritative tenant/document grants, a dedicated review record and authenticated reads and decisions. |
| The existing local-filesystem example does not establish distributed checkpoint compatibility or identify the authoritative proposal. | Pin the exact SDK/image, validate its native pending tool-use block, bind the review on the host, and exercise approve and deny from independent Python processes. |
| The existing planner accepts a task string. Its reviewed executor ignores incoming documents. Guest output can contain arbitrary receipt text. | Add a document-specific route and two-node fixture, capture a tenant-scoped immutable input and read the effect from the host broker by logical slot. |

Code checked in this worktree includes the [worker completion handler](../../../marie/serve/runtimes/worker/request_handling.py), [executor](../../../marie/executor/agent/agent_executor.py), [planner](../../../marie/query_planner/agent_tool_review_planner.py), [state enum](../../../marie/scheduler/state.py), [activation SQL](../../../config/psql/schema/lease/002_activate_from_lease.sql), [DAG aggregation](../../../config/psql/schema/lease/013_resolve_dag_state.sql) and [current bearer auth](../../../marie/auth/auth_bearer.py).

## Local execution evidence

A synthetic probe used `marie.agent.Agent`, the repository's deterministic [ReplyModel](../../../tests/agent/reply_model.py), the native Strands HITL intervention, and a single tool that writes a marker. With Strands **1.69.0** the first process stopped before the write and exported a session snapshot as JSON. Two fresh processes independently restored that same snapshot. Denial produced a tool error with no marker. Approval produced a successful tool result and the expected marker. Both agent loops finished with `end_turn`. The pending assistant message carried the tool-use ID, name and arguments. This experiment establishes the SDK portion on one machine using synthetic data. The [existing local example](../../../examples/agents/resume_agent_approval.py) illustrates the public package entry point.

The following command exercised the current scheduler and executor behavior. It yielded **47 passed and 7 expected failures**, plus one existing DocList annotation warning. All seven expected failures belong to pending dispatch-confirmation contracts. They remain visible release risks wherever an isolated attempt can be dispatched ambiguously.

```sh
python -m pytest -q --confcutdir=tests/integration/agent \
  tests/integration/agent/test_query_plan_tool_review.py \
  tests/unit/job/test_gateway_job_distributor.py \
  tests/unit/scheduler/test_run_lease_renewal.py \
  tests/unit/scheduler/test_stopped_attempt_fencing.py \
  tests/unit/scheduler/test_dispatch_confirmation_race.py
```

## Second Claude CLI review and revisions

A fresh Claude CLI invocation reviewed the revised specification and implementation plan, focusing on races. The following changes address its seven findings.

| Failure raised in review | Agreed contract |
| --- | --- |
| Loss of the resumed worker sends the job through ordinary lease recovery. | Exclude durable jobs from generic recovery. The isolated scheduler may fence the lost attempt and atomically requeue the same approved continuation once. A denied lost attempt can finalize with the recorded denial. |
| An attempt-scoped idempotency key prevents the replacement from retrieving the first receipt. | Use a stable reviewed operation key across segments. The current attempt is an authorization check on every request. |
| A new model proposal or worker crash can turn a denial into an apparent business failure. | Fix denial at decision commit. Resume the agent with a negative answer and record text when available. Workflow cancellation or expiry still blocks the dependent. |
| Generic resume can resurrect a cancelled job, and DAG cancellation can overlook a parked one. | Disable generic resume for the profile, extend both cancellation predicates and lock the parent cancellation intent on authoritative transitions. |
| A rerun could report an older generation's committed note as its own. | Require a new job for a business rerun and verify receipt generation and digest at finalization and consumption. |
| A dead origin host can hold the decided job indefinitely. | Time-bound the cleanup acknowledgement, quarantine affected capacity, and allow another eligible node to claim the continuation after fencing. |
| Reviewer offboarding after the vote has no defined consequence. | The accepted vote records authority at decision time. Reviewer role removal bars further access via that grant. Tenant or document revocation cancels outstanding authority. |

The [generic cancel and resume builders](../../../marie/scheduler/repository/plans.py) and [queue-scoped expired-lease claim](../../../config/psql/schema/lease/019_queue_scoped_run_recovery.sql) confirm why the new states need distinct handling. Existing [DAG aggregation](../../../config/psql/schema/lease/013_resolve_dag_state.sql) already treats any state outside its terminal lists as unfinished. Preserve that behavior in both schema distributions and test it alongside dependency eligibility.

## Remaining qualification

Two independent CLI passes reviewed the design. The only new execution evidence is the single-machine SDK probe and baseline regression run. Release still requires implementing the contract and demonstrating PostgreSQL races, human authentication and revocation, read-only input, actual VM teardown, two-host recovery and an overnight soak. The deployment owner also needs to select the identity source, maximum entitlement lag, cleanup timeout, capacity budget and service objectives. [Durable specification](../specs/2026-12-03-durable-invoice-tool-review.md) · [Implementation plan](../plans/2026-12-03-agent-executor-firecracker.md)
