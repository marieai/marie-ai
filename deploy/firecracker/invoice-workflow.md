# Review an invoice note in Marie Studio

For the same scheduler job suspended and restored across fresh Firecracker VMs,
use the [durable suspension guide](durable-suspension.md). This guide retains the
separate producer/publication example and standalone guest qualification.

This example uses two ordinary scheduler executions and one assigned Studio approval. An upstream application submits an invoice number, immutable document ID, revision and total in minor units. The first job prepares the note. Its successful fenced completion stores the note in `job.output` and emits a CloudEvent in the same transaction. The human-review target verifies that output and puts the exact note in the assigned reviewer's Studio queue.

Approving the note admits a second job on `agent_executor://agent/run`. Its registered action returns a publication receipt containing the reviewed text, source job and DAG, document revision and proposal digest. The receipt is the example's business output. Rejection ends the workflow at the review. While the request is pending, there is no publication job and no worker reserved for the review.

CloudEvents owns review triggering and workflow continuation. The registered
`human_review` target creates the request; `ai.marie.review.completed.v1` routes
an approved decision to the registered agent target. Studio's decision API only
records the human response. It does not call a dedicated HITL trigger or scheduler
resume endpoint. The older polling HITL executor nodes are a separate path.

## Install and register the executors

Use the same Marie-AI release on the scheduler, gateway and workers. In a repository checkout, install the example wheel on the scheduler and proposal worker. Build the publication action with the shared plugin runtime. Install the resulting archive at a versioned, read-only path on the agent workers.

```bash
uv pip install --no-deps ./packages/marie-workflow-examples ./packages/marie-plugin-daemon/python_runtime
python -m marie_workflow_examples.invoice.build_plugin invoice-note-v1.zip
sha256sum invoice-note-v1.zip
```

Enable the event bus under the gateway's `with` settings. Add `invoice-proposal` to `job_scheduler_kwargs.query_planners.planners`. The scheduler must consume the queue used in the registrations below. The planner publishes a single immutable JSON node whose revision and definition digest are checked on admission.

```yaml
event_bus:
  enabled: true
job_scheduler_kwargs:
  query_planners:
    planners:
      - name: invoice-proposal
        py_module: marie_workflow_examples.invoice.planner
```

Merge the producer and publication route into the flow for the selected fabric. Use the ordinary plugin-capable `agent_executor` registration. Its embedded plugin daemon needs the `marie-plugin-daemon` executable and `uv`. Give the process read access to the installed archive. Keep executor RPCs on the trusted fabric and reserve the publication action for the approval-bound registration.

```yaml
executors:
  - name: invoice_proposal_executor
    uses:
      jtype: InvoiceProposalExecutor
      py_modules: [marie_workflow_examples.invoice.executor]
  - name: agent_executor
    uses:
      jtype: AgentExecutor
      py_modules: [marie.executor.agent.agent_executor]
      with:
        plugins:
          - package: marie/invoice-note
            path: /opt/marie/plugins/invoice-note-v1.zip
            actions: [publish]
        agent_routes:
          invoice-note@v1:
            package: marie/invoice-note
            action: publish
```

## Register the workflow for the organization

Use a shared PostgreSQL database containing the current Marie scheduler and shared runtime tables. Set `ORG` and `REVIEWER` to the organization and reviewer UUIDs, and `FABRIC` and `QUEUE` to deployed names. Select the database using normal libpq settings. The reviewer must be an active organization member. Scheduler bootstrap installs the review completion trigger.

```bash
python -m marie_workflow_examples.invoice.registrations \
  --org "$ORG" --reviewer "$REVIEWER" \
  --fabric "$FABRIC" --queue "$QUEUE" > invoice-registrations.json

registry() {
  python -m marie.events.admin --organization-id "$ORG" "$@"
}
for alias in invoice-producer invoice-review invoice-publish invoice-results; do
  jq --arg alias "$alias" '.targets[$alias]' invoice-registrations.json |
    registry target put "$alias" -
done
jq '.publisher' invoice-registrations.json |
  registry source put invoice-submitted - --kind external
jq '.source' invoice-registrations.json |
  registry source put invoice-proposed - --kind workflow
jq '.publication_source' invoice-registrations.json |
  registry source put invoice-published - --kind workflow
```

In Studio, open **Automation → Event subscriptions** as an administrator of the organization. Create the four subscriptions from `invoice-registrations.json.rules`. For each one, use the generated name and event pattern, select its registered destination, and set its input path to `$.data`. Record the UUID of the `invoice-results` rule for the reviewer application. To change a subscription later, edit it by name.

The proposal source projects the job and DAG IDs, organization, document identity, revision, note and digest. The publication rule matches the authoritative review source, `invoice-review` binding and `approve` decision. The adapter reads back the approved snapshot, checks organization, assignee, binding and revision, and presents that original data to the action. Keep each rule and both the producing job and delivery evidence for the lifetime of outstanding reviews. [Event target and source registration](../../docs/event-bus-targets.md)

The `invoice-results` log destination receives a CloudEvent for each completed invoice review. After approval, the successful publication job commits its receipt and an `example.invoice.published.v1` CloudEvent in one transaction. The event carries the receipt in `data` and the review UUID in `causationid`. With an organization credential granted `events:read`, the reviewer application server can read both events from `GET /api/events/rules/{invoice-results-rule-id}/deliveries`.

## Submit an invoice and inspect the receipt

The standalone reviewer lets an assigned user submit an invoice, inspect the proposed note, approve or reject it, and see the publication receipt in a browser. [Run the external reviewer](../../packages/marie-workflow-examples/README.md#run-the-external-reviewer)

For a command-line submission, follow the steps below.

Give the application key `events:publish` for the exact source `urn:marie:organization:$ORG:invoice-submitted` from the registration manifest. In Studio, open **Automation → Event subscriptions → Application access** to set the grant. Set `GATEWAY` to the HTTPS address of the event gateway. Use the same CloudEvent ID when retrying the same invoice revision.

```bash
read -rs -p 'Invoice publisher API key: ' event_token
echo
event=$(jq -nc --arg source "urn:marie:organization:$ORG:invoice-submitted" '{
  specversion:"1.0",id:"invoice-17-revision-3",source:$source,
  type:"example.invoice.submitted.v1",datacontenttype:"application/json",
  data:{document_id:"invoice-17",document_revision:3,invoice_number:"INV-17",
        currency:"USD",total_minor_units:11925}
}')
printf 'Authorization: Bearer %s\n' "$event_token" |
  curl --fail-with-body --silent --show-error --header @- -H 'Content-Type: application/cloudevents+json' \
  --data "$event" "$GATEWAY/api/events/put"
unset event_token
```

Open the assigned approval in Studio. It should show **Invoice INV-17 totals USD 119.25.** Verify the revision, then approve or reject. In the organization's subscriptions, inspect the delivery receipt on `invoice-publish`. Its `execution_id` identifies the admitted publication DAG. Inspect that job's `output` for `publication_id`, `note`, `proposal_sha256`, `source_job_id` and `source_dag_id`. A delivery retry recovers the same admission. A repeated executor attempt computes the same publication ID from the organization, document, revision and approved note, and only the current attempt can complete the job. The example performs no external accounting or payment operation.

## Verify locally

Use a disposable local PostgreSQL instance. The test creates and drops a database and exercises the actual packaged plugin through the embedded daemon. It uses the runtime review tables and writes the final response in SQL to exercise the same completion trigger as the UI.

```bash
MARIE_EVENT_BUS_TEST_PORT=5433 python -m pytest -q packages/marie-workflow-examples/tests tests/integration/agent/test_invoice_approval.py
```

### Exercise the gateway and Studio completion together

The cross-service test submits both invoices through the external reviewer's HTTP interface. It runs the event gateway, event router, PostgreSQL, proposal executor, Studio HITL inbox and signed waitpoint, and the packaged publication action. It stops routing before each decision and restarts it afterward, then checks the reviewer's history for the rejection and the approved publication receipt.

Use a disposable PostgreSQL server and a Studio checkout with dependencies
installed. Generate its Prisma client and build the database package first:

```bash
# From the Studio checkout; these commands use no deployment environment file.
DOTENV_CONFIG_PATH=/dev/null \
  DATABASE_URL=postgresql://postgres@127.0.0.1:5433/postgres \
  pnpm --filter @marie/db exec prisma generate
pnpm --filter @marie/db build

# From the Marie-AI checkout, with the example and plugin runtime installed.
MARIE_EVENT_BUS_TEST_PORT=5433 \
  MARIE_STUDIO_TEST_CHECKOUT=/path/to/marie-studio \
  python -m pytest -q tests/integration/agent/test_invoice_studio.py
```

The test creates its own database, uses synthetic reviewer credentials and
removes the database afterward. A pending review has no active job and no
publication job. Approval produces one publication job and the reviewed receipt;
rejection produces none.

The test serves the reviewer, gateway and Studio HITL routes over loopback HTTP. It issues a test user session and drives scheduler attempts directly. A deployment trial also exercises organization sign-in, scheduler polling and worker discovery. The invoice publication uses the ordinary host agent executor. Firecracker guest execution has a separate test below.

The optional Firecracker test image exercises PDF extraction and native Strands tool interruption in one VM followed by snapshot restoration in a fresh VM. It is a guest protocol test with a simulated approval response. Build it on an x86_64 KVM test host using the tools in the [Firecracker deployment guide](README.md).

```bash
deploy/firecracker/build-image.sh /tmp/marie-invoice-guest --invoice-example
MARIE_INVOICE_FIRECRACKER_ASSETS=/tmp/marie-invoice-guest python -m pytest -q \
  tests/integration/agent/firecracker/test_kvm.py \
  tests/integration/agent/firecracker/test_extractor.py -k 'invoice or extractor'
```
