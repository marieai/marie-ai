# Review an invoice note in Marie Studio

This example uses two ordinary scheduler executions and one assigned Studio approval. An upstream application submits an invoice number, immutable document ID, revision and total in minor units. The first job prepares the note. Its successful fenced completion stores the note in `job.output` and emits a CloudEvent in the same transaction. The human-review target verifies that output and puts the exact note in the assigned reviewer's Studio queue.

Approving the note admits a second job on `agent_executor://agent/run`. Its registered action returns a publication receipt containing the reviewed text, source job and DAG, document revision and proposal digest. The receipt is the example's business output. Rejection ends the workflow at the review. While the request is pending, there is no publication job and no worker reserved for the review.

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

## Connect the workflow to the existing tenant

Use a shared PostgreSQL database containing the current Marie scheduler, event registries and Studio tables. Set `ORG`, `TENANT`, `REVIEWER` to the corresponding UUIDs, and `FABRIC` and `QUEUE` to deployed names. Select the database using normal libpq settings. The reviewer must be an active organization member. With the Studio tables installed, activate the shared completion trigger.

```bash
psql -X -v ON_ERROR_STOP=1 -c 'SELECT marie_scheduler.install_event_review_completion()'
python -m marie_workflow_examples.invoice.registrations \
  --org "$ORG" --tenant "$TENANT" --reviewer "$REVIEWER" \
  --fabric "$FABRIC" --queue "$QUEUE" > invoice-registrations.json

registry() {
  python -m marie.events.admin --organization-id "$ORG" --tenant-id "$TENANT" "$@"
}
for alias in invoice-producer invoice-review invoice-publish; do
  jq --arg alias "$alias" '.targets[$alias]' invoice-registrations.json |
    registry target put "$alias" -
done
jq '.source' invoice-registrations.json |
  registry source put invoice-proposed - --kind workflow
```

Apply the three objects in `invoice-registrations.json.rules` to this tenant's event subscriptions. Each object pins an operator-controlled target. On first setup, create each subscription once using `POST /api/events/rules`. For an existing subscription, update its ID with `PUT /api/events/rules/{rule_id}`. A tenant service credential with `events:read` and `events:rules:write` can perform both operations. Set `GATEWAY` to its HTTPS base URL.

```bash
read -rs -p 'Studio rule-management API key: ' event_token
echo
event_api() {
  printf 'Authorization: Bearer %s\n' "$event_token" |
    curl --fail-with-body --silent --show-error --header @- "$@"
}
rules=$(event_api "$GATEWAY/api/events/rules")
while IFS= read -r rule; do
  name=$(jq -r .name <<< "$rule")
  id=$(jq -er --arg name "$name" '[.[]|select(.name==$name)|.id] |
          if length>1 then error("duplicate rule name") else .[0] // "" end' <<< "$rules") || break
  if [[ -n "$id" ]]; then
    event_api -X PUT -H 'Content-Type: application/json' --data "$rule" "$GATEWAY/api/events/rules/$id"
  else
    event_api -H 'Content-Type: application/json' --data "$rule" "$GATEWAY/api/events/rules"
  fi
done < <(jq -c '.rules[]' invoice-registrations.json)
unset event_token
```

The proposal source projects the job and DAG IDs, tenant and workspace, document identity, revision, note and digest. The publication rule matches the authoritative review source, `invoice-review` binding and `approve` decision. The adapter reads back the approved snapshot, checks tenant, assignee, binding and revision, and presents that original data to the action. Keep each rule and both the producing job and delivery evidence for the lifetime of outstanding reviews. [Event target and source registration](../../docs/event-bus-targets.md)

## Submit an invoice and inspect the receipt

Give a Studio application key `events:publish` for the exact external source `urn:marie:tenant:$TENANT:invoice-submitted`. In Studio, open **Automation → Event subscriptions → Application access** to set the grant. Use that key with the `event_api` function above. Use the same CloudEvent ID when retrying the same invoice revision.

```bash
read -rs -p 'Invoice publisher API key: ' event_token
echo
event=$(jq -nc --arg source "urn:marie:tenant:$TENANT:invoice-submitted" '{
  specversion:"1.0",id:"invoice-17-revision-3",source:$source,
  type:"example.invoice.submitted.v1",datacontenttype:"application/json",
  data:{document_id:"invoice-17",document_revision:3,invoice_number:"INV-17",
        currency:"USD",total_minor_units:11925}
}')
event_api -H 'Content-Type: application/cloudevents+json' \
  --data "$event" "$GATEWAY/api/events/put"
unset event_token
```

Open the assigned approval in Studio. It should show **Invoice INV-17 totals USD 119.25.** Verify the revision, then approve or reject. In the tenant's subscriptions, inspect the delivery receipt on `invoice-publish`. Its `execution_id` identifies the admitted publication DAG. Inspect that job's `output` for `publication_id`, `note`, `proposal_sha256`, `source_job_id` and `source_dag_id`. A delivery retry recovers the same admission. A repeated executor attempt computes the same publication ID from the tenant, workspace, document, revision and approved note, and only the current attempt can complete the job. The example performs no external accounting or payment operation.

## Verify locally

Use a disposable local PostgreSQL instance. The test creates and drops a database and exercises the actual packaged plugin through the embedded daemon. It supplies Studio's approval table contract and writes the final response in SQL to exercise the same completion trigger as the UI.

```bash
MARIE_EVENT_BUS_TEST_PORT=5433 python -m pytest -q packages/marie-workflow-examples/tests tests/integration/agent/test_invoice_approval.py
```

The optional Firecracker test image exercises PDF extraction and native Strands tool interruption in one VM followed by snapshot restoration in a fresh VM. It is a guest protocol test with a simulated approval response. Build it on an x86_64 KVM test host using the tools in the [Firecracker deployment guide](README.md).

```bash
deploy/firecracker/build-image.sh /tmp/marie-invoice-guest --invoice-example
MARIE_INVOICE_FIRECRACKER_ASSETS=/tmp/marie-invoice-guest python -m pytest -q \
  tests/integration/agent/firecracker/test_kvm.py \
  tests/integration/agent/firecracker/test_extractor.py -k 'invoice or extractor'
```
