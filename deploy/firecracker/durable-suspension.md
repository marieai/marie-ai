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

Install the standalone `marie-agent` and `marie-workflow-examples` packages in the
worker environment. Build the invoice image in an empty directory:

```bash
deploy/firecracker/build-image.sh /tmp/marie-invoice-assets --invoice-example
```

Install the example's note table once in the scheduler database after scheduler
bootstrap. From the Marie-AI checkout, select the deployment's libpq service and run:

```bash
PGSERVICE=marie_scheduler psql -X -v ON_ERROR_STOP=1 \
  -f packages/marie-workflow-examples/src/marie_workflow_examples/invoice/notes.sql
```

The same `notes.sql` ships in the workflow-examples wheel. Run it with a role
that can create the example schema and reference `marie_scheduler.job`.
If the invoice worker uses a separate database role, give it
`USAGE` on `marie_workflow_examples` and `SELECT, INSERT` on `invoice_note`.
Only deployments running this example need this step.

Follow the [profile signing and supervisor setup](README.md). Include
`"capability": "invoice"` in the signed `profile.json`, alongside its model,
endpoint, SDK version and asset hashes. The supervisor obtains input-drive
permission from this signed capability. Manifests without a capability retain
the text-only behavior.

Configure the existing executor registration:

```yaml
executors:
  - name: agent_executor
    uses:
      jtype: AgentExecutor
      py_modules:
        - marie.executor.agent.agent_executor
      with:
        firecracker:
          capability: invoice
          supervisor_socket: /run/marie-firecracker/control
          profile_dir: /opt/marie/firecracker-profile
          profile_digest: ${{ ENV.MARIE_FIRECRACKER_PROFILE }}
          profile_public_key: ${{ ENV.MARIE_FIRECRACKER_PROFILE_PUBLIC_KEY }}
          input_root: /var/lib/marie/invoices
          database_dsn_env: MARIE_AGENT_DATABASE_DSN
          checkpoint_key_env: MARIE_AGENT_CHECKPOINT_KEY
          timeout_seconds: 60
          suspension_timeout_seconds: 86400
          max_tokens: 2048
```

Supply `MARIE_AGENT_DATABASE_DSN` through the deployment credential store, using
the scheduler service database role. `MARIE_AGENT_CHECKPOINT_KEY` contains a
base64-encoded 32-byte encryption key shared by authorized continuation workers.
The variable names are configuration; their values do not belong in YAML or job
parameters. Model credentials remain on the host.

The supervisor also needs the scheduler/event-bus transaction permissions used
by suspension cleanup, in addition to the ordinary attempt-claim permission.
Use its existing `MARIE_FIRECRACKER_DSN` service binding. Keep its node identity and
private inventory directory persistent across restarts and profile rotation.

Submit the node through a normal query plan with endpoint
`agent_executor://agent/execute` and these executor parameters:

```json
{
  "task": "Read the invoice and propose its summary using publish_invoice_note.",
  "document_id": "invoice-17",
  "document_revision": 1,
  "input_path": "invoice-17.pdf",
  "input_sha256": "<SHA-256 of the admitted PDF bytes>"
}
```

The gateway stamps the authenticated organization. The executor reads authoritative parameters from PostgreSQL;
caller-provided scope and task overrides do not select checkpoint authority.
The PDF path is relative to `input_root`; symlinks and traversal are rejected.
Resume reads the authenticated snapshot, so it does not reopen the original PDF.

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

`job_suspension` retains the encrypted native checkpoint, pending call, organization, expiry and cleanup receipt. The job references its current wait by UUID. Public events carry the
reviewable proposal and correlation identifiers. The original attempt is closed,
run/acquisition leases are cleared, and the worker releases its VM before
acknowledging cleanup. An early decision stays recorded until positive cleanup
confirmation makes the job schedulable.

The node supervisor reconciles lost worker acknowledgments from its durable reaper
inventory, including receipts created under older profiles. Missing cleanup proof
keeps continuation blocked; absence of a heartbeat is not proof of teardown.
Non-Firecracker executors using `SuspensionStore` must confirm their own resource
cleanup. Preserve the checkpoint key and the signed image/profile used by waiting
sessions until those sessions finish. Changing either can prevent restoration.

`publish_due_timers` publishes `ai.marie.timer.elapsed.v1` once per due wait;
the normal event router performs wake-up. Expiration is independent of run leases.
Cancellation invalidates the current wait. Reset requires confirmed cleanup and
rotates the session so old events and checkpoints cannot resume the new run.

## Run qualification

Use an owned disposable PostgreSQL server with the `vector` extension available.
The tests create and remove their own databases. Install the packages and test
dependencies in a dedicated Python environment.

```bash
MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT=<port> \
MARIE_EVENT_BUS_TEST_PORT=<port> \
python -m pytest -q \
  tests/integration/scheduler/test_durable_suspension.py \
  tests/integration/agent/test_invoice_note_store.py \
  tests/integration/scheduler/test_suspension_upgrade.py \
  tests/events/test_suspension_targets_postgres.py \
  tests/integration/scheduler/test_gateway_suspension_stress.py
```

The VM/Studio test additionally uses `MARIE_INVOICE_FIRECRACKER_ASSETS` pointing to
the built invoice assets and `MARIE_STUDIO_TEST_CHECKOUT` pointing to a Studio
checkout with dependencies installed. It requires `/dev/kvm` access. Run
`tests/integration/scheduler/test_gateway_suspension_firecracker.py` with those
bindings. The stress harness exercises real gateway submission handlers, dual
schedulers, PostgreSQL and CloudEvent routing; its ordinary executor and capacity
transport are simulated. Privileged jailer tests remain separate host checks.

For multiple-gateway HA qualification, also provide an owned disposable etcd
service on a non-default port. These tests start separate gateway processes with
production HTTP routes, shared PostgreSQL and real etcd capacity, then kill a
gateway process and verify recovery. The load test uses deterministic workers;
the native test runs the real invoice agent across gateway loss during a wait.

```bash
MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT=<owned-postgres-port> \
MARIE_SUSPENSION_HA_ETCD_PORT=<owned-etcd-port> \
MARIE_SUSPENSION_HA_DAGS=300 \
MARIE_SUSPENSION_HA_REPORT=/tmp/scheduler-ha-report.json \
python -m pytest -q -s tests/integration/scheduler/test_gateway_suspension_ha.py

MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT=<owned-postgres-port> \
MARIE_SUSPENSION_HA_ETCD_PORT=<owned-etcd-port> \
MARIE_INVOICE_FIRECRACKER_ASSETS=<built-invoice-assets> \
MARIE_STUDIO_TEST_CHECKOUT=<studio-checkout> \
MARIE_NATIVE_HA_REPORT=/tmp/native-ha-report.json \
python -m pytest -q -s tests/integration/scheduler/test_gateway_suspension_native_ha.py
```

The HA harness bypasses deployment construction and uses a fixture JobManager
bridge and executor forwarding. It does not qualify a load balancer, PostgreSQL
or etcd cluster failover, or privileged jailer confinement for the invoice flow.

Apply the scheduler SQL bundle before starting the gateway. Startup validates
the suspension schema. While durable waits remain, run a gateway version that
supports `suspended`. Deploy the matching Studio changes and regenerate its
Prisma client through the normal Studio build.
