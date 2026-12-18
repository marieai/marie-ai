# Register event targets and workflow sources

An organization registers each event source and destination once in `marie_runtime`. An organization subscription references its destination by alias. On save, the gateway resolves the alias within the organization and pins the registration ID and configuration digest. A changed executable definition requires a new rule revision. Use a distinct alias to support two definitions concurrently.

Active organization owners and administrators can create organization log destinations, HTTPS destinations and incoming webhooks in Studio at `/automation/event-subscriptions`. Use the trusted operator CLI for scheduler jobs, DAGs, agents, human reviews, gRPC methods and named-node workflow publication. [Organization access and credential setup](event-bus.md#enable-the-shared-deployment)

## Operator commands

Run the commands from the Marie-AI Python environment with a trusted libpq connection to the scheduler and runtime database. Set `ORG` to the organization's UUID. A database service file selected by `PGSERVICE` can supply the host, database, role and TLS configuration.

```bash
registry() {
  python -m marie.events.admin --organization-id "$ORG" "$@"
}

printf '%s\n' '{"type":"log"}' | registry target put audit -
registry target list
registry target disable audit
registry target enable audit

registry source list --kind external
registry source list --kind workflow
registry source list --kind webhook
```

`target put` and `source put` take a JSON file or `-` for standard input. Reapplying the same alias updates the registration and preserves an explicit disable. Disable a source by ID with `registry source disable "$REGISTRATION_ID"` and re-enable it with `registry source enable "$REGISTRATION_ID"`. A disabled source retains its URI reservation.

### Register a shared HTTP publisher

An operator can give a shared external HTTP source a named registration and enable or disable it by ID. Register its exact CloudEvents source URI under an alias, then grant applications access to that URI.

```bash
SOURCE="https://events.example/organizations/$ORG/claims"
jq -n --arg source "$SOURCE" '{source:$source}' | registry source put claims - --kind external
python -m marie.events.manage_access grant \
  --principal-id "$PRINCIPAL" --key-id "$KEY_ID" --organization-id "$ORG" \
  --scope events:publish --source "$SOURCE"
```

Grant that same URI to each authorized application's event credential, using its application principal. The gateway derives the organization from the current grant. Disabling the registration stops publication to this URI in that organization. Other organizations can register the same URI and alias and manage their own grants and registrations independently.

## Messaging destinations

Configure each worker's journal path, RabbitMQ connection, OTLP endpoint and gRPC broker in the gateway's `toast` deployment settings. Supply credentials through deployment secret references. Keep these settings consistent across each fabric's workers. PostgreSQL already keeps committed events in the event log.

PostgreSQL stores organization destination aliases in `marie_runtime.event_target_registration`. Subscription filters, targets, retry policies and enabled state live in `marie_scheduler.event_rule` and `event_rule_revision`. When a new fabric first starts, the gateway seeds one platform notification subscription with its enabled transports. With no enabled transports, the initial subscription is disabled. Further restarts preserve the stored policy. If an older default contains a `psql` binding, the first upgraded gateway removes that binding in a new revision. A rule left without targets becomes disabled. Earlier events and revisions keep their history. Upgrade all gateways on a fabric before making operator edits.

Use a trusted libpq connection to read the fabric's subscription and save edits. The CLI pins both the event filter and the delivery targets to the named fabric. A successful edit applies to subsequent publications.

```bash
platform() { python -m marie.events.platform_subscription --fabric east "$@"; }
platform get > current.json
jq '{enabled, pattern, targets} | .pattern.type = ["gateway.capacity.exhausted"]
    | .targets = [{"id":"live","type":"messaging","binding":"grpc_stream"}]' current.json > policy.json
platform put policy.json --expected-revision "$(jq -r .revision current.json)"
```

Use `--expected-revision 0` to provision a fabric before its first gateway starts. A concurrent edit or startup seed changes the revision and causes stale writes to fail. Read the current revision before retrying. To pause delivery, set `enabled` to `false` and retain the targets for later use. Supported bindings are `native`, `rabbitmq`, `otel` and `grpc_stream`. Enable each selected transport on the fabric's workers before routing events to it.

List failed platform deliveries with `platform deliveries --dead-only`. After repairing a destination, run `platform redrive "$DELIVERY_ID" --request-id repair-17` to reopen the same delivery. Run `platform skip "$DELIVERY_ID" --request-id release-18` to release an ordered lane. Each action records the PostgreSQL login and request ID. Repeat the same ID when retrying the same action.

For example, enable the RabbitMQ transport in the gateway configuration and register the destination once in the organization.

```bash
printf '%s\n' '{"type":"messaging","transport":"rabbitmq","fabric_group_id":"east"}' | registry target put rabbit-events -
```

Select `rabbit-events` as a destination when saving an organization subscription. The RabbitMQ adapter declares a durable all-events queue for the scope and publishes with the event type as its routing key. Platform exchanges and queues use the namespace `platform.<fabric>`. Organization exchanges and queues use `organization.<organization UUID>`. Broker access policies must restrict consumers to their namespaces. The sender waits for a broker confirmation. Delivery is at least once. Consumers can deduplicate using the stable delivery ID. A gRPC stream receipt acknowledges the live handoff. Connected gateways use PostgreSQL LISTEN to receive that handoff and verify each subscriber's permissions. Studio uses its pooled gateway credential for connection status and explicitly authorized fabric topics. Organization streams require an organization grant with `events:read`. Stream timestamps are Unix milliseconds. Offline subscribers can use available in-memory replay or the durable bus replay mechanisms where authorized.

## Start a validation DAG from a subscription

Publish the workflow definition to the target fabric. Save its published `plan_definition` object as `plan.json`. Create a registration which pins that object, the published revision and the queue.

```bash
digest=$(python -c 'import hashlib; from pathlib import Path; from marie.events.json_codec import loads,dumps; p=loads(Path("plan.json").read_bytes()); print(hashlib.sha256(dumps(p,allow_nan=False,sort_keys=True,separators=(",",":")).encode()).hexdigest())')
jq -n --arg digest "$digest" '{
  type:"dag",fabric_group_id:"document-processing",queue:"validation",
  planner:"validate-extracted-fields",revision:"3",plan_sha256:$digest,
  input_schema:{type:"object",required:["document_id","document_revision"],
    properties:{document_id:{type:"string"},document_revision:{type:"integer",minimum:1}}}
}' | registry target put validate-fields -
```

In Studio create a subscription with this pattern, mapped input and target. The Studio server verifies organization administration when it submits the rule. A credential with an organization-scoped `events:rules:write` grant can manage that organization’s rules.

```json
{
  "name": "Validate extracted fields",
  "pattern": {"type": ["ai.marie.document.fields_extracted.v1"]},
  "targets": [
    {"id": "validation", "type": "dag", "binding": "validate-fields", "input_path": "$.data"}
  ]
}
```

The dispatcher verifies the pinned revision and digest and submits the graph through the scheduler. A `job` registration takes `queue`, `planner` and `fabric_group_id`. The transformed input is available to planners and executors in `metadata.event_input` and to job inspection in `run_config`. The delivery supplies the authenticated organization and occurrence context. The registration supplies the planner and fabric. DAG, job and agent targets store their admission receipts in the scheduler transaction that creates the DAG and children. A retry recovers that receipt. An intentional replay has a new delivery ID.

## Publish when a named DAG node succeeds

This example uses a dedicated event credential for the native workflow. A principal serving both roles can add direct publication to its grant after the workflow source has been registered. Set `WORKFLOW_KEY_ID` to its event credential UUID and choose a stable `WORKFLOW_PRINCIPAL` UUID. Register its exact workflow source, queue, planner, executable node and explicit data projection. The following example uses the planner node named `Extract fields`.

```bash
WORKFLOW_KEY_ID=55555555-5555-4555-8555-555555555555
WORKFLOW_PRINCIPAL=66666666-6666-4666-8666-666666666666
WORKFLOW_SOURCE="https://events.example/organizations/$ORG/workflows/fields-extracted"

python -m marie.events.manage_access grant \
  --principal-id "$WORKFLOW_PRINCIPAL" --key-id "$WORKFLOW_KEY_ID" --organization-id "$ORG" \
  --scope events:emit --source "$WORKFLOW_SOURCE"

registration=$(jq -n --arg principal "$WORKFLOW_PRINCIPAL" --arg source "$WORKFLOW_SOURCE" '{
  source:$source,type:"ai.marie.document.fields_extracted.v1",queue:"extraction",
  planner:"extract-invoice",node:"Extract fields",publisher_principal_id:$principal,
  input_paths:{job:"$.job_id",dag:"$.dag_id",document:"$.output.document_id",
    revision:"$.output.document_revision",fields:"$.output.fields_ref"},
  input_template:{job_id:"<job>",dag_id:"<dag>",document_id:"<document>",
    document_revision:"<revision>",fields_ref:"<fields>"}
}' | registry source put extracted - --kind workflow)
REGISTRATION_ID=$(jq -r .id <<<"$registration")
```

Submit the workflow through its registered gateway endpoint. Use the bearer value of the bound workflow key. Supply `ref_type`, `ref_id` and an optional object `run_config` holding input for the published planner.

```bash
GATEWAY=https://gateway.example
read -rs -p 'Workflow event credential: ' workflow_token
echo
printf 'Authorization: Bearer %s\n' "$workflow_token" |
  curl --fail-with-body --silent --show-error --header @- \
    -H 'Content-Type: application/json' \
    --data '{"ref_type":"invoice","ref_id":"invoice-7","run_config":{"document_id":"invoice-7"}}' \
    "$GATEWAY/api/events/workflows/$REGISTRATION_ID/submit"
unset workflow_token
```

A successful fenced node transition and the projected event commit in the same transaction. The scheduler checks that the submitted credential still has an active grant for the registration, owner and source. For a DAG admitted through an event target, use `target_binding` with its registered admission alias. The hook verifies that admission's reserved execution identity. Project durable document IDs and references from the actual completion output or workflow input. Native chains propagate correlation and immediate cause and allow up to 16 hops.

## Human review and agents

Register a `human_review` target with a runtime `assigned_user_id` and `title`. Map the committed `document_id`, integer `document_revision`, `dag_id` and `job_id` to the target. Return the reviewed fields and durable references in the producing executor's explicit `job_output` object. The scheduler persists that object with the successful attempt. Marie verifies the active reviewer membership, producing job ownership and values against that output before writing an approval request to `marie_runtime.hitl_request`. A producing job inherits review scope from its authenticated event registration or scoped gateway credential. The delivery receipt includes `review_id`.

Register an `agent` with `queue`, `fabric_group_id`, a versioned `agent_ref` such as `field-suggestion@v2` and a matching `revision` of `v2`. Configure that exact route on the agent executor and pin its deployment artifact. The dispatcher submits an `agent_executor://agent/run` node with the delivery ID as its idempotency key. The scheduler receipt confirms admission. The agent runtime executes the tools and manages subsequent retries.

For an agent requiring human approval, set `approval_binding` to the registered review alias. Scheduler bootstrap installs the completion trigger on the shared review table.

For a new suspended job, subscribe to `ai.marie.review.completed.v1` from `urn:marie:review:<organization UUID>`. Configure the event pattern with `data.decision` matching `approve` and `data.binding` matching the review alias. Map `$.data` to the agent. The completion trigger checks the original delivery and receipt, current assignee and membership, final recorded response and immutable review payload. The agent adapter checks the evidence and document revision again before admission. The review decision and its native event commit together, including when the public publishing quota is exhausted. An organization subscription can resume the current wait through its pinned organization destination. Retain the delivery and ownership evidence for the lifetime of the review.

## Register incoming and outgoing webhooks

For an operator-owned receiver, put only public routing and mapping fields in JSON. Supply the signing key through stdin or an inherited file descriptor. This example assumes the secret manager has mounted a UTF-8 signing key at each named file. Use distinct keys for the two directions.

```bash
printf '%s\n' '{"type":"http","url":"https://receiver.example/events","timeout_seconds":10}' |
  registry target put signed-notification - --signing-key-fd 3 3</run/credentials/outgoing-webhook

jq -n --arg source "https://events.example/organizations/$ORG/providers/scanner" '{
  source:$source,type:"ai.marie.scan.completed.v1",id_path:"$.id",data_path:"$.document"
}' > scanner.json
registration=$(registry source put scanner scanner.json --kind webhook --signing-key-fd 0 \
  </run/credentials/incoming-webhook)
printf '%s/api/events/webhooks/%s\n' "$GATEWAY" "$(jq -r .id <<<"$registration")"
```

Incoming providers send `X-Marie-Signature: sha256=<lowercase hex HMAC-SHA256>` over the exact raw body. A registration may set `signature_header` to a different header name. Outbound HTTPS receivers verify the same signature header and deduplicate using `X-Marie-Delivery-Id`. A 2xx response acknowledges delivery. The worker connects to resolved public addresses and follows no redirects. HTTP and gRPC timeouts can be set to at most 30 seconds.

A `grpc` target takes `address` in `host:port` form, an installed generated `proto_module`, qualified `service`, unary `method` and string `receipt_field`. The receiver returns a durable acceptance ID in that field and receives the stable delivery ID in `x-marie-delivery-id` metadata. TLS uses the worker's trusted root certificates. A `log` target records the delivery and event identities without logging the body.

## Webhook signing credentials

Store one deployment-wide `MARIE_EVENT_WEBHOOK_MASTER_KEY` in your platform secret manager. Use a base64 or URL-safe base64 encoding of 32 random bytes, including padding. Provision the same value to the trusted CLI, gateways and workers that access signing credentials. Each registration's signing key is a 16–4096 byte UTF-8 secret, sealed with AES-GCM and bound to the direction, organization and registration ID. Listing targets or sources omits the key. The CLI accepts the key on a pipe or file descriptor and consumes a final line ending.

To rotate a signing key, repeat the registration with its JSON spec and a new key descriptor, coordinating the switch with the provider or receiver. Omitting the descriptor on an existing registration preserves the current key. Studio administrators can rotate keys on organization-managed webhooks.

Plan deployment wrapping-key rotation across all readers and both registration tables. Retain the old wrapping key in the secret manager and backup recovery policy. Schedule a maintenance window, stop signing traffic and workers, and re-seal every incoming and outgoing registration under the new wrapping key using the corresponding signing secret and ownership context. Switch every reader consistently, verify a signed incoming and outgoing call, then resume traffic. Existing ciphertext requires its original wrapping key until re-sealed.

## Verify registrations locally

Substitute the port of a disposable local PostgreSQL server for 55432.

```bash
MARIE_EVENT_BUS_TEST_PORT=55432 .venv/bin/python -m pytest \
  tests/events/test_admin_postgres.py tests/events/test_access_postgres.py tests/events/test_targets*.py
```

The PostgreSQL fixtures create and drop temporary databases. Qualify actual planners, hosted receivers, Studio accounts and executor deployments in their target environment.
