# Resume scheduled Strands agents on fresh Firecracker VMs

The invoice capability runs `agent_executor://agent/execute` in Firecracker and
suspends the existing scheduler job when native Strands interrupts a tool call.
The DAG, job and agent session keep their identities. Continuations receive new
attempt and VM identities without consuming the retry budget. A genuine failed
attempt still uses normal retry policy.

The guest currently supports the reviewed `publish_invoice_note` tool. Its
destination is `marie_workflow_examples.invoice_note`. Each row contains one
approved note and its stable tool-call identity. Purging the DAG also removes
its published notes. The underlying scheduler wait primitive also supports external
events, timers, webhooks, external dependencies and manual pauses.

## Configure the worker

Install the invoice example package on the worker and its note table in the scheduler database. Build and sign the application release using the [Firecracker deployment guide](README.md). The release includes the invoice Box profile, PDF extractor and guest model client.

```sh
uv pip install --no-deps ./packages/marie-workflow-examples
psql -v ON_ERROR_STOP=1 -f packages/marie-workflow-examples/src/marie_workflow_examples/invoice/notes.sql
```

Select the workloads served by the worker in the flow.

```yaml
executors:
  - name: agent_executor
    uses:
      jtype: AgentExecutor
      py_modules: [marie.executor.agent.agent_executor]
      with:
        sandbox:
          release: signed-application-guest
          workloads: [default, invoice]
          input_roots:
            invoice: /var/lib/marie/invoices
```

Submit an endpoint node on `agent_executor://agent/execute` with these parameters. The running agent supplies its model or inherits the Studio Chat Assistant model, followed by the system AI default. The guest model endpoint must be reachable inside the VM.

```json
{
  "workload": "invoice",
  "task": "Read the invoice and propose its summary using publish_invoice_note.",
  "document_id": "invoice-17",
  "document_revision": 1,
  "input_path": "invoice-17.pdf",
  "input_sha256": "<SHA-256 of the admitted PDF bytes>"
}
```

The worker verifies the file under the configured input root. The guest extracts text from the PDF and runs the Strands agent. When the agent asks to publish a note, the scheduler stores its snapshot as JSON bytes and associates it with the organization, job, session, input and release. After approval or rejection, a fresh guest restores the snapshot. The host writes each approved note under its original tool-call identity.

Finish any reviews started with the retired signed invoice image before switching that worker to the release. Those checkpoints are bound to the original image and key.

## Register CloudEvent review and continuation rules

Register destinations and subscriptions once for the organization through the event registry and rules API. Configure a `human_review`
target named `invoice-review` with the assigned Studio user, and this
operator-managed continuation target:

```json
{
  "type": "resume",
  "queue": "<scheduler queue>",
  "fabric_group_id": "<execution fabric>",
  "approval_binding": "invoice-review"
}
```

Route `ai.marie.job.suspended.v1` from
`urn:marie:suspension:<organization>` to `invoice-review`, using
`input_path: "$.data"`. Route `ai.marie.review.completed.v1` from
`urn:marie:review:<organization>` to the `resume` target with the same
input path and a pattern matching `data.binding: ["invoice-review"]`.
Allow both `approve` and `reject`: denial must resume the interrupted agent so it
can report the denied tool result. Narrow rules to the intended workflow's public
proposal fields when several workflows share an organization.

### Approve a pending tool call

In Studio, the assigned reviewer opens the **HITL Inbox** at `/hitl`, selects the
request, and reviews the proposed invoice note. Choose **Approve** or **Reject**
and click **Submit Response**. Studio writes the vote to shared runtime storage.
The database verifies the completed request with `event_review_decision` and
emits the completion event in that transaction.

The resume target verifies the decision and its binding to the current suspension.
The executor restores the interrupted Strands call and supplies the decision.
Approval lets the tool publish the reviewed note. Its job, session and Strands
tool-use ID identify the saved row. A retried call returns the same receipt. Rejection resumes the agent with a denied
tool result and creates no artifact.

A normal Strands tool returns its result directly. For a standalone example that
asks for approval in the terminal, see [human_in_the_loop.py](../../examples/agents/human_in_the_loop.py).

## Observe and recover waits

`job_suspension` retains the native checkpoint, pending call, organization, expiry and cleanup receipt. The job references its current wait by UUID. Public events carry the
reviewable proposal and correlation identifiers. The original attempt is closed,
run/acquisition leases are cleared, and the worker releases its VM before
acknowledging cleanup. An early decision stays recorded until positive cleanup
confirmation makes the job schedulable.

The node supervisor reconciles lost worker acknowledgments from its durable reaper
inventory, including receipts created under older profiles. Missing cleanup proof
keeps continuation blocked; absence of a heartbeat is not proof of teardown.
Non-Firecracker executors using `SuspensionStore` must confirm their own resource
cleanup. Preserve the release used by waiting sessions until their reviews finish.

`publish_due_timers` publishes `ai.marie.timer.elapsed.v1` once per due wait;
the normal event router performs wake-up. Expiration is independent of run leases.
Cancellation invalidates the current wait. Reset requires confirmed cleanup and
rotates the session so old events and checkpoints cannot resume the new run.

## Run qualification

The VM tests use the guest-local synthetic model packaged in `sandbox-canary`. Build the image with the [canary instructions](README.md#run-a-disposable-canary). Point `MARIE_SANDBOX_TEST_KVM` at its assets and run:

```sh
pytest tests/integration/agent/firecracker/test_kvm.py tests/integration/agent/firecracker/test_extractor.py
```

For a scheduler and Studio review run, also set `MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT` to a disposable pgvector PostgreSQL server and `MARIE_STUDIO_TEST_CHECKOUT` to a built Studio checkout. Run `tests/integration/scheduler/test_gateway_suspension_firecracker.py`. The failover suite also uses a disposable etcd endpoint supplied through `MARIE_SUSPENSION_HA_ETCD_PORT`.
