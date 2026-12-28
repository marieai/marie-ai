# Run the Marie event bus

The gateway commits each accepted CloudEvent to PostgreSQL and returns a receipt. The delivery worker matches committed organization events to that organization's subscriptions. Each matching destination gets its own delivery and retry history. [Target and workflow guide](event-bus-targets.md)

## Event ownership and delivery

| Scope | Publisher and owner | Who receives it |
| --- | --- | --- |
| ORGANIZATION | An authenticated publisher or registered source in the organization | Matching organization subscriptions. gRPC reads and replay require a current grant for that organization. |
| PLATFORM | A trusted gateway publishes a fabric's infrastructure state transition. | Deployment-managed subscriptions on that fabric. Reading the gRPC stream requires `runtime-observability` for that fabric. |

Use `marie.events.publish.publish_organization`, or `marie.events.publish.publish_platform`, inside the producer's database transaction. `Toast.notify()` also appends to this log. A rollback discards the event. The worker owns transport calls, independent retries and delivery receipts. Platform and organization subscriptions share the same worker and default bus.

Gateways collect capacity measurements every five seconds. Current values are available through the gateway capacity API and observable gauges. LLM dashboard snapshots use the live gRPC stream and its bounded in-memory replay buffer. The durable bus records observed transitions into and out of capacity exhaustion and LLM snapshot unavailability. The gateway instance is the subject of each observation.

## Enable the shared deployment

The gateway enables the bus by default. To disable it, set `event_bus.enabled: false` in the gateway configuration.

For this pre-release branch, point the gateway at a freshly bootstrapped database when testing organization-local sources. An earlier development database can report the same scheduler revision while still enforcing global source uniqueness.

The schema owner can publish after bootstrap. If services connect as separate database roles, give each trusted role `USAGE` on `marie_scheduler` and `EXECUTE` on the functions it calls. The HTTP gateway uses `event_bus_publish_external_batch(uuid,jsonb)` after authenticating the account and checking each exact source against its grant. The database requires the organization’s external producer identity to exist before accepting an event. If the operator configured a named external source, that registration must also be enabled. Native organization producers, including the signed webhook receiver, use `event_bus_publish(uuid,jsonb)`. Trusted platform publishers use `event_bus_publish_platform(jsonb)`. The scheduler uses `event_bus_publish_dag_phase(uuid,text)` for admitted DAGs. These functions run with their owner's table privileges. The two functions that take an organization UUID trust their database caller to establish that organization. Application clients use the authenticated HTTP endpoint. Publication requires no grant on the internal append functions.

The scheduler installs the shared identity tables in `marie_runtime`. Studio manages users, membership and API keys there. Event grants bind separate organization event credentials to permitted operations. Workspace API keys cannot receive event grants. Gateways and workers read registrations from `marie_runtime`. A new source, target or key takes effect on subsequent requests without a gateway restart. For signed webhooks, provide the same deployment-level wrapping key to the provisioning process, gateways and delivery workers. [Signing credentials and rotation](event-bus-targets.md#webhook-signing-credentials)

In Marie Studio, open **Automation → Event subscriptions** at `/automation/event-subscriptions` in the active organization. Active organization owners and administrators can manage organization subscriptions, log and HTTPS destinations, incoming webhooks and application access, and inspect delivery history. Use **Dead letters** to retry one delivery or replay a single event. Use the gateway API to skip a blocked delivery or replay a range. Studio reads and writes the shared PostgreSQL database directly. You can manage subscriptions while the gateway is offline. The Studio API verifies the signed-in user's active owner or administrator membership on each request. The gateway and workers handle incoming HTTP events and delivery when running.

If Studio uses a separate database role, grant it access to the event tables in both schemas. It reads the delivery view and receipt positions, locks membership and target rows, writes rules and revisions, and manages registrations, event credentials and grants. The role must be able to call `marie_runtime.put_event_access_grant` and reserve source identities in `marie_scheduler.event_bus_source`. Install the runtime schema through `148_event_operations.sql`. Grant bootstrap `SELECT` and `INSERT` on `marie_runtime.event_webhook_key_identity` and `SELECT` on `marie_runtime.event_webhook_secret`. Give Studio and the registration CLI only `SELECT` on the key identity. Provisioning roles need select, insert and update access to `marie_runtime.event_webhook_secret`. The inbound gateway and delivery workers read it when verifying or signing requests. Studio also reads `marie_runtime.event_webhook_secret_history`. Database triggers enforce rotation windows, expiration and audit history for Studio and CLI writes. Registration lists, histories and enablement changes work without opening the platform key. See [Webhook signing credentials](event-bus-targets.md#webhook-signing-credentials).

**Overview** reports activity for events and deliveries created in the last 24 hours. Success rate uses succeeded and dead deliveries. Latency runs from delivery creation to success. Queue depth counts all waiting and retrying deliveries. Processing lag starts at the oldest due delivery or event awaiting matching. These figures come from the active organization’s event and delivery records and remain available when the gateway or telemetry service is offline.

Platform administrators can check **Observability → Infrastructure → Reporting gateways** for the selected Runtime Fabric. The gateway exports `marie_event_router_last_success` through its existing OpenTelemetry meter. The value is the Unix timestamp of the last successful matching, replay and delivery claim cycle. Idle scans count. A failed scan leaves the previous timestamp unchanged. Studio uses the current gateway process and the infrastructure freshness window. Missing telemetry alone cannot establish a router outage.

**Event explorer** shows incoming and archived CloudEvents. Select an event to see its payload, matched subscriptions and deliveries. **Deliveries** shows each attempt, response code when available, error category and scheduled retry. **Retry delivery** keeps the original delivery ID and pinned destination revision. **Replay event** evaluates the current subscription and can repeat successful deliveries to all its destinations. A replay leaves the original dead letter in place, including any ordering block. Both actions queue work in PostgreSQL, so they can be submitted while the gateway is offline.

The Studio API listens on `event_activity` using a dedicated PostgreSQL session. SSE carries change signals only. Studio refreshes queries on change and falls back to 15-second refreshes while disconnected. Use a session-capable database connection for LISTEN. With separate database roles, Studio also needs read access to event history and attempts, update access to delivery state, and select and insert access to dispositions and replays.

Direct publishers and registered workflow submitters use organization event credentials with database grants. [Gateway credential configuration](gateway-authentication.md)

## Enroll an application

As an organization owner or administrator, open **Automation → Event subscriptions → Application access**. Choose **New event credential**, enter a name and copy the credential ID and `mev_` bearer token. The token appears once and starts without permissions.

Choose **Grant access**. Select the event credential by name, enable `events:publish`, and add an exact source such as `urn:marie:organization:11111111-1111-4111-8111-111111111111:extraction`. Use the organization's UUID in the URI. Saving the grant registers that exact organization source for API publication and authorizes the key in the same transaction. The application can then publish with its existing bearer.

Use the same tab to edit, revoke or restore an application grant. Revoking a grant stops every key bound to that principal and keeps its saved permissions and source list. **Restore** reapplies that complete policy. Edit it after restoration if permissions need to change. A platform operator's revocation locks the principal until an operator explicitly runs `grant` for it again. Keys attached to one principal during rotation share its policy. Applications can share an organization-registered external source. Native submitters need `events:emit` and a workflow source registered for their principal. A principal with both `events:emit` and `events:publish` can use each source for its registered producer kind. [Register workflow publication](event-bus-targets.md#publish-when-a-named-dag-node-succeeds)

For automation or an initial allocation on an external domain, run the trusted operator CLI from the Marie-AI Python environment. Select the scheduler database through normal libpq settings, such as a configured `PGSERVICE`. Use the **event credential ID**, the organization UUID and an application principal UUID. Retain the principal UUID for subsequent updates.

```bash
ORG=11111111-1111-4111-8111-111111111111
KEY_ID=33333333-3333-4333-8333-333333333333
PRINCIPAL=44444444-4444-4444-8444-444444444444
SOURCE="urn:marie:organization:$ORG:extraction"

python -m marie.events.manage_access grant \
  --principal-id "$PRINCIPAL" --key-id "$KEY_ID" --organization-id "$ORG" \
  --scope events:publish --source "$SOURCE"
```

`grant` sets the complete policy for that principal. Repeat `--source` for each permitted URI. For example, granting `https://events.example/orders` authorizes that exact source. Publishing under `https://events.example/orders/eu` requires its own registration and grant. Within an organization, a source URI identifies one producer kind. Use distinct source URIs for API publication, provider webhooks and native workflow facts in the same organization. Other organizations can register the same external URI and alias, grant access to their own publishers and replay their own occurrences independently. The gateway checks the key and active organization membership on every request.

For rotation, issue a replacement event credential to the same user and organization, bind it to the existing principal, then switch the application to the new key. Native workflows recheck the submitting key when they emit completion events. Let workflows submitted with the old key finish before removing its binding if you need those events. To stop all keys on the principal and lock Studio reactivation, run `revoke`.

Removing a URI from one grant preserves the organization's registration. Other applications can still receive a grant for that exact URI. Disabling a named external source pauses publication for all its keys, including a key whose grant is restored during the pause.

```bash
python -m marie.events.manage_access bind --principal-id "$PRINCIPAL" --key-id "$NEW_KEY_ID"
python -m marie.events.manage_access unbind --key-id "$KEY_ID"
python -m marie.events.manage_access revoke --principal-id "$PRINCIPAL"
```

## Publish and inspect a delivery

Before publishing, open **Event subscriptions** in Studio. Add a log destination with alias `audit` and create a subscription matching `{"type":["ai.marie.extracted.v1"]}`. Select the `audit` destination and enable the subscription. Each organization can have up to 300 subscriptions. Disabling a subscription preserves its place in that quota.

From the application client, set `GATEWAY` to the gateway HTTPS base URL, set `SOURCE` to the exact URI authorized above and use the bearer value of its event credential. The example reads the bearer silently and passes the header to curl over stdin.

```bash
GATEWAY=https://gateway.example
SOURCE=urn:marie:organization:11111111-1111-4111-8111-111111111111:extraction
read -rs -p 'Application event credential: ' event_token
echo
event_api() {
  printf 'Authorization: Bearer %s\n' "$event_token" |
    curl --fail-with-body --silent --show-error --header @- "$@"
}

event=$(jq -nc --arg source "$SOURCE" '{
  specversion:"1.0",id:"invoice-7.v3",source:$source,type:"ai.marie.extracted.v1",
  subject:"invoice-7",data:{revision:3}
}')
receipt=$(event_api -H 'Content-Type: application/cloudevents+json' \
  --data "$event" "$GATEWAY/api/events/put")
jq . <<<"$receipt"
```

The receipt includes the producer's `source` and `id`, Marie's `event_id` UUID, the integer `event_log_id` and a status. Repeat the request to get `duplicate` with the same identifiers. Reusing the occurrence with changed content returns HTTP 409. In Studio, inspect the subscription's deliveries. API consumers can inspect `GET /api/events/events/{event_id}` or `GET /api/events/rules/{rule_id}/deliveries` with a principal granted `events:read`.

The gateway accepts structured UTF-8 CloudEvents 1.0 JSON with object-valued or absent `data`, up to 256 KiB per event. The source URI can use up to 2,048 bytes and the event ID up to 512 UTF-8 bytes. The bus rejects longer values. Use a stable producer URI and an occurrence ID such as a UUID. Send an array of up to 100 events with `application/cloudevents-batch+json`. Inspect each member's status and index. Invalid members and identity conflicts can coexist with accepted members. Unauthorized sources cause HTTP 403 and roll back the entire request. On HTTP 429 honor `Retry-After` and retry with the original IDs. The initial organization quota is 100 new events per second with a burst of 500.

## Subscribe to job lifecycle events

An admitted job publishes `<queue>.scheduled` with its DAG and jobs in one transaction. Set `MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT=true` to also append `<queue>.accepted` in that transaction. Activation appends `<queue>.started`. Terminal resolution appends `<queue>.completed` or `<queue>.failed` in the state change transaction. Repeating a transition returns the same occurrence. A failed submission can emit `<queue>.failed` before the DAG exists.

The source is `urn:marie:job:<organization-uuid>`. The subject and correlation ID carry the submission UUID. The occurrence ID is `<submission-uuid>/<phase>`. The JSON data contains `job_id` and `status`. For example, a rule can match `{"type":["extract.completed"]}` and read the completed DAG ID at `$.data.job_id`.

Scheduled gateway jobs inherit the configured deployment key's `organization_id`. An enabled key with no organization, tenant or workspace binding uses the organization marked `is_default` in `marie_runtime.organization`. Studio marks its initial organization during setup. On an existing installation, designate exactly one default or bind the submitting key to its organization. The scheduler stores the owner on the DAG and every job, including when `event_bus.enabled` is false.

A registered workflow inherits its authorized source registration, and a job launched by a bus target inherits its delivery binding. Direct REST executor requests use an organization-bound key for lifecycle notifications.

## Receive a provider webhook

In Studio, register an incoming webhook in the active organization. Give it an alias, event type, stable provider ID path (for example `$.id`), object data path (for example `$.document`) and a shared signing key. Choose an unused inbound secret or create one in the registration panel. Studio assigns the organization source URI and returns the registration ID. Only the registered signature authorizes an incoming request. Provider JSON fields can describe business data but cannot select an occurrence owner. The operator CLI also supports provider-specific source URIs. [Operator registration commands](event-bus-targets.md#register-incoming-and-outgoing-webhooks)

The provider posts its raw JSON to `/api/events/webhooks/{registration_id}` with header `Webhook-Signature: sha256=<lowercase hex HMAC-SHA256 of the exact body>`. The signed body `{"id":"scan-7","document":{"revision":3}}` produces an event with `id="scan-7"` and `data={"revision":3}`. Use a provider ID that survives retries.

## Retry, redrive and replay

Deliveries share a 20-delivery in-flight limit per organization. Platform deliveries have the same limit per fabric. A stalled platform destination on one fabric leaves the other fabrics' capacity available.

Each rule can fan out to one to five independently configured targets. The default is one initial call plus up to nine retries and a maximum retry age of 86,400 seconds. Configure `retry.max_retries` and `retry.max_age_seconds` on a target. The retry clock starts at the first target attempt. Redriving opens a new window at the operator request. Transient failures back off with jitter. Permanent errors such as an invalid input transform can go directly to the dead-letter list. Receivers should record the delivery ID alongside their side effect because a worker can lose its acknowledgement after the receiver accepts the call.

With a `subject`, an ordered target serializes live deliveries for the same source and subject. A dead delivery blocks that lane by default. Other subjects and targets can proceed. Set `on_dead: skip` if later deliveries should proceed automatically.

| Operation | Request | Result |
| --- | --- | --- |
| Inspect a failure | `GET /api/events/dead-letters`, then `GET /api/events/deliveries/{delivery_id}` | Inspect the target, error, retry limit and recorded attempts. |
| Retry a repaired target | `POST /api/events/dead-letters/redrive` with `{"delivery_id":"<UUID>","request_id":"repair-17"}` | Reopens the same delivery with a fresh retry budget and its previous attempt history. |
| Release a blocked lane | `POST /api/events/dead-letters/skip` with the delivery ID and a new operator request ID | Records the disposition and releases later events in that lane. |
| Preview historical matches | `POST /api/events/rules/{rule_id}/replay` with `{"from":100,"to":200,"dry_run":true}` | Counts matches and returns a sample. The range is inclusive. Use two log positions or two timestamps with offsets. |
| Run a replay | POST to the same replay endpoint with `{"from":100,"to":200,"request_id":"rebuild-17"}`, then `GET /api/events/replays/{id}` | Uses the selected rule revision. An intentional replay creates fresh delivery IDs. Set `dedupe_against_original:true` to fill gaps in live delivery creation. |

Retry an operator action using its original request ID if the response was lost. Disabling a rule stops new live matches until it is enabled again. Use an explicit range replay to cover the interval. Rule enable/disable does not implement a subscriber pause cursor.

## Store delivery references

Deliveries reference the stable event receipt and the immutable rule revision's target instead of storing another event envelope and target configuration. They retain their transformed input, leases, retry state and receipt. `event_delivery_readable` reconstructs the event from the active/archive history view and the target from its pinned revision. Rule edits and physical archiving do not change an existing delivery's input or destination.

These definitions target a fresh database. They do not migrate an earlier development delivery schema.

## Keep the active event log small

PostgreSQL `LISTEN/NOTIFY` wakes the matcher and delivery worker after commit. Pending work and delivery leases live in tables. On restart, reconnection or a missed notification, the worker polls for outstanding work. The default fallback interval is one second. The listener requires a session-preserving database connection.

The scheduler registers a bounded SQL job in the existing `pg_cron` coordinator. By default it moves eligible bus events older than seven days from `marie_scheduler.event_log` into `marie_scheduler.event_log_archive`, up to 10,000 rows per minute. An unmatched event becomes eligible after matching finishes. Unfinished deliveries, unresolved dead letters and affected active replays hold their events in the active log. Event lookup, duplicate detection and replay continue across the move. Scheduler jobs have their own lifecycle.

At the default schedule, the archive can move at most 10,000 rows per minute even when every batch finishes on time. For a sustained 500 newly eligible events per second, 30,000 rows become eligible each minute. Shorten the schedule and measure maintenance duration, backlog and scheduler latency at the expected volume.

Run a single maintenance batch in the scheduler database with this query.

```sql
SELECT marie_scheduler.event_bus_archive(now() - interval '7 days', 10000);
```

The scheduler reserves the exact source `urn:marie:job:<organization UUID>` for job lifecycle events.

Set `archive.enabled: false` or explicitly set `event_bus.enabled: false` and restart the gateway to remove this schedule. This release retains the archive and delivery history indefinitely. Provision space for both. Existing addressed sensor events keep their independent cleanup policy.

## Verify an installation

Publish the same occurrence twice. Inspect one event ID, one live delivery and the duplicate receipt. For workflow and agent qualification, use a registered planner, an active reviewer account and the target fabric's deployed executor. Exercise incoming and outgoing signing with your actual receiver. Test the Studio owner/admin workflow with a real session.

Run PostgreSQL integration tests from the Marie-AI checkout against a disposable local server. Substitute its port for 55432. The fixtures create and drop temporary databases.

```bash
MARIE_EVENT_BUS_TEST_PORT=55432 .venv/bin/python -m pytest tests/events
```

Existing Studio and sensor streams continue to write addressed events. Before enrolling a large existing Studio stream, verify its cursor handles PostgreSQL's 64-bit event log position.
