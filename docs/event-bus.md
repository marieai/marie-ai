# Run the Marie event bus

The gateway commits each accepted CloudEvent to PostgreSQL and returns a receipt. The delivery worker matches committed organization events to that organization's subscriptions. Each matching destination gets its own delivery and retry history. [Target and workflow guide](event-bus-targets.md)

## Event ownership and delivery

| Scope | Publisher and owner | Who receives it |
| --- | --- | --- |
| ORGANIZATION | An admitted organization webhook or trusted native publisher with an organization ID and no tenant | Matching organization subscriptions. |
| TENANT | An admitted publisher with an authenticated organization and tenant | Matching organization subscriptions and compatible tenant-filtered subscriptions. A tenant gRPC stream requires a current `events:read` grant. |
| PLATFORM | A trusted gateway publishes a fabric's infrastructure state transition. Organization, tenant and workspace are null. | Deployment-managed subscriptions on that fabric. Reading the gRPC stream requires `runtime-observability` for that fabric. |

Use `marie.events.publish.publish_organization` with an optional occurrence tenant, or `marie.events.publish.publish_platform`, inside the producer's database transaction. `Toast.notify()` also appends to this log. A rollback discards the event. The worker owns transport calls, independent retries and delivery receipts. Platform and tenant subscriptions share the same worker and default bus.

Gateways collect capacity measurements every five seconds. Current values are available through the gateway capacity API and observable gauges. LLM dashboard snapshots use the live gRPC stream and its bounded in-memory replay buffer. The durable bus records observed transitions into and out of capacity exhaustion and LLM snapshot unavailability. The gateway instance is the subject of each observation.

## Enable the shared deployment

The gateway enables the bus by default. The scheduler applies PostgreSQL migrations through 122. If the gateway connects with a separate trusted publisher role, grant that role EXECUTE on `marie_scheduler.event_bus_publish_platform(jsonb)` along with its usual event-table privileges. Grant a separate trusted scheduler role EXECUTE on `marie_scheduler.event_bus_publish_dag_phase(uuid,text)` for admitted DAG lifecycle events. To disable the bus explicitly, set `event_bus.enabled: false` in the gateway configuration.

Stop older gateway workers before migrating a shared database, then start the updated workers and enable the messaging subscriptions. Until migration 117 commits, revision 111 can acknowledge a tenant messaging delivery without sending it. Revision 117 rejects legacy claims and acknowledgements for messaging deliveries and protects pending platform events. Current workers recover expired leases. If old workers previously processed messaging targets, inspect their delivery receipts against the destination before requesting a replay.

Use the shared database containing `marie_runtime.organization`, `marie_runtime.tenant` and Studio's identity tables in `marie_studio`. Grants bind existing Studio key IDs to active tenants. Gateways and workers read registrations from `marie_runtime`. A new tenant, source, target or key takes effect on subsequent requests without a gateway restart. For signed webhooks, provide the same deployment-level wrapping key to the provisioning process, gateways and delivery workers. [Signing credentials and rotation](event-bus-targets.md#webhook-signing-credentials)

In Marie Studio, open **Automation → Event subscriptions** at `/automation/event-subscriptions` in the active organization. Active organization owners and administrators can manage organization subscriptions, log and HTTPS destinations, incoming webhooks and application access, and inspect delivery history. Use the gateway API for redrive, skip and replay. Studio calls the gateway from its server with the **existing Fabric gateway connection**. Give that connection's deployment service key (`mas_`) the `event-management` scope in its gateway auth entry. Omit organization, tenant and workspace fields on this service key. This scope lets the service forward the signed-in user's identity. The gateway separately verifies that user's active organization membership and owner or administrator role on each management request. Grant the scope once per management service connection. Direct publishers and workflow submitters use Studio-issued API keys with database grants. [Gateway credential configuration](gateway-authentication.md)

If a test installation used per-tenant event keys, sources or targets in YAML, enroll those applications and registrations in the database when upgrading. Keep the original source URIs and destination aliases, and review the destination and input mapping on each existing subscription. The gateway rejects the obsolete configuration at startup.

## Enroll an application

Issue a service or user API key in Studio for an active member of the tenant's organization. Open **Automation → Event subscriptions → Application access**, select the active tenant, then choose **Grant access**. Select the Studio key by name, enable `events:publish`, and add an exact source such as `urn:marie:tenant:22222222-2222-4222-8222-222222222222:extraction`. Use the selected tenant's UUID in the URI. Save the grant. The application can publish immediately using its existing bearer. The access screen never displays the bearer.

Use the same tab to edit, revoke or restore a tenant grant. Studio revocation stops every key bound to that principal and keeps its saved permissions and source list. **Restore** reapplies that complete policy. Edit it after restoration if permissions need to change. A platform operator's revocation locks the principal until an operator explicitly runs `grant` for it again. Keys attached to one principal during rotation share its policy. Workspace-bound keys stay on their original provisioning path. A new publisher may choose exact sources in its own `urn:marie:tenant:<tenant UUID>:` namespace. Administrators can grant the same organization-registered external URI to several tenant-bound applications. Each occurrence uses the tenant on the authenticated grant. A private application can also use an exact URI already reserved to that tenant for direct publication, or a source within an active HTTP(S) subtree that a platform operator has authorized for the tenant. Native submitters need `events:emit` and an operator-registered workflow source for the same principal. One principal can hold both `events:publish` and `events:emit`. Include its exact registered workflow URIs alongside its direct sources or HTTP(S) subtrees. A workflow URI only authorizes the corresponding native submission. Direct HTTP publication still requires an external URI. When granting both scopes through the CLI, register the workflow source first so the grant writer can distinguish it from a new direct source. [Register workflow publication](event-bus-targets.md#publish-when-a-named-dag-node-succeeds)

For automation or an initial allocation on an external domain, run the trusted operator CLI from the Marie-AI Python environment. Select the scheduler database through normal libpq settings, such as a configured `PGSERVICE`. Use the Studio API **key ID**, the existing tenant UUID and an application principal UUID. Retain the principal UUID for subsequent updates.

```bash
ORG=11111111-1111-4111-8111-111111111111
TENANT=22222222-2222-4222-8222-222222222222
KEY_ID=33333333-3333-4333-8333-333333333333
PRINCIPAL=44444444-4444-4444-8444-444444444444
SOURCE="urn:marie:tenant:$TENANT:extraction"

python -m marie.events.manage_access grant \
  --principal-id "$PRINCIPAL" --key-id "$KEY_ID" --tenant-id "$TENANT" \
  --scope events:publish --source "$SOURCE"
```

`grant` sets the complete policy for that principal. Use `--source` for an exact URI or `--source-subtree` for an HTTP(S) origin and path prefix matched on path-segment boundaries. Each registered source belongs to one organization and producer kind. Private source reservations retain their tenant restriction. Use distinct source URIs for API publication, provider webhooks and native workflow facts. An optional `--workspace-id` restricts publication to an active Studio workspace and limits the grant to `events:publish` and/or `events:emit`. Key enablement, membership, workspace and tenant status are checked when authorizing requests.

For rotation, issue a replacement Studio key to the same user and organization, bind it to the existing principal, move the caller to the new key, then remove the old binding. To stop all keys on the principal and lock Studio reactivation, run `revoke`. To disable additional principals previously granted access under the same subtree, revoke them individually. Source reservations retain their owner and producer kind when a credential is revoked. These commands operate on IDs and take no bearer secret.

```bash
python -m marie.events.manage_access bind --principal-id "$PRINCIPAL" --key-id "$NEW_KEY_ID"
python -m marie.events.manage_access unbind --key-id "$KEY_ID"
python -m marie.events.manage_access revoke --principal-id "$PRINCIPAL"
```

## Publish and inspect a delivery

Before publishing, open **Event subscriptions** in Studio. Add a log destination with alias `audit` and create a subscription matching `{"type":["ai.marie.extracted.v1"]}`. Select the `audit` destination and enable the subscription. Each organization can have up to 300 subscriptions. One shared subscription covers all eligible tenants. Disabling a subscription preserves its place in that quota.

From the application client, set `GATEWAY` to the gateway HTTPS base URL, set `SOURCE` to the exact URI authorized above and use the bearer value of its Studio-issued key. The example reads the bearer silently and passes the header to curl over stdin.

```bash
GATEWAY=https://gateway.example
SOURCE=urn:marie:tenant:22222222-2222-4222-8222-222222222222:extraction
read -rs -p 'Application Studio API key: ' event_token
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

The gateway accepts structured UTF-8 CloudEvents 1.0 JSON with object-valued or absent `data`, up to 256 KiB per event. Send an array of up to 100 events with `application/cloudevents-batch+json`. Inspect each member's status and index. Invalid members and identity conflicts can coexist with accepted members. Unauthorized sources cause HTTP 403 and roll back the entire request. On HTTP 429 honor `Retry-After` and retry with the original IDs. The initial organization quota is 100 new events per second with a burst of 500.

## Subscribe to job lifecycle events

An admitted job publishes `<queue>.scheduled` with its DAG and jobs in one transaction. Set `MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT=true` to also append `<queue>.accepted` in that transaction. Activation appends `<queue>.started`. Terminal resolution appends `<queue>.completed` or `<queue>.failed` in the state change transaction. Repeating a transition returns the same occurrence. A failed submission can emit `<queue>.failed` before the DAG exists.

The source is `urn:marie:job:<organization-uuid>` for an organization-only job and `urn:marie:job:<organization-uuid>:<tenant-uuid>` for a job with an authenticated tenant. The subject and correlation ID carry the submission UUID. The occurrence ID is `<submission-uuid>/<phase>`. The JSON data contains `job_id` and `status`. For example, a rule can match `{"type":["extract.completed"]}` and read the completed DAG ID at `$.data.job_id`.

For gateway submissions and direct REST executor requests, set `organization_id` on the submitting key's server-side configuration. Include an active `tenant_id` and optional `workspace_id` when the job carries that context. A registered workflow inherits its authorized source registration, and a job launched by a bus target inherits its delivery binding. The scheduler persists this ownership on the DAG. Jobs submitted with unbound keys and DAGs created before the ownership migration execute without owned lifecycle events. Gateway admissions report an `event_notifications` explanation for unbound keys. Setting `event_bus.enabled: false` suppresses job lifecycle publication on that gateway and scheduler.

## Receive a provider webhook

In Studio, register an incoming webhook in the active organization. Give it an alias, event type, stable provider ID path (for example `$.id`), object data path (for example `$.document`) and a shared signing key. Studio assigns the organization source URI and returns the registration ID. Only the registered signature authorizes an incoming request. Provider JSON fields can describe business data but cannot select an occurrence owner. The operator CLI also supports provider-specific source URIs. [Operator registration commands](event-bus-targets.md#register-incoming-and-outgoing-webhooks)

The provider posts its raw JSON to `/api/events/webhooks/{registration_id}` with header `X-Marie-Signature: sha256=<lowercase hex HMAC-SHA256 of the exact body>`. The signed body `{"id":"scan-7","document":{"revision":3}}` produces an event with `id="scan-7"` and `data={"revision":3}`. Use a provider ID that survives retries.

## Retry, redrive and replay

Organization deliveries, including events with tenant context, share a 20-delivery in-flight limit per organization. Platform deliveries have the same limit per fabric. A stalled platform destination on one fabric leaves the other fabrics' capacity available.

Each rule can fan out to one to five independently configured targets. The default is one initial call plus up to nine retries and a maximum retry age of 86,400 seconds. Configure `retry.max_retries` and `retry.max_age_seconds` on a target. The retry clock starts at the first target attempt. Redriving opens a new window at the operator request. Transient failures back off with jitter. Permanent errors such as an invalid input transform can go directly to the dead-letter list. Receivers should record the delivery ID alongside their side effect because a worker can lose its acknowledgement after the receiver accepts the call.

With a `subject`, an ordered target serializes live deliveries for the same source and subject. A dead delivery blocks that lane by default. An inactive tenant holds deliveries authorized by a legacy tenant rule or a private target. Already admitted organization deliveries to shared destinations retain their occurrence context and continue. Other subjects and targets can proceed. Set `on_dead: skip` if later deliveries should proceed automatically.

| Operation | Request | Result |
| --- | --- | --- |
| Inspect a failure | `GET /api/events/dead-letters`, then `GET /api/events/deliveries/{delivery_id}` | Inspect the target, error, retry limit and recorded attempts. |
| Retry a repaired target | `POST /api/events/dead-letters/redrive` with `{"delivery_id":"<UUID>","request_id":"repair-17"}` | Reopens the same delivery with a fresh retry budget and its previous attempt history. |
| Release a blocked lane | `POST /api/events/dead-letters/skip` with the delivery ID and a new operator request ID | Records the disposition and releases later events in that lane. |
| Preview historical matches | `POST /api/events/rules/{rule_id}/replay` with `{"from":100,"to":200,"dry_run":true}` | Counts matches and returns a sample. The range is inclusive. Use two log positions or two timestamps with offsets. |
| Run a replay | POST to the same replay endpoint with `{"from":100,"to":200,"request_id":"rebuild-17"}`, then `GET /api/events/replays/{id}` | Uses the selected rule revision. An intentional replay creates fresh delivery IDs. Set `dedupe_against_original:true` to fill gaps in live delivery creation. |

Retry an operator action using its original request ID if the response was lost. Disabling a rule stops new live matches until it is enabled again. Use an explicit range replay to cover the interval. Rule enable/disable does not implement a subscriber pause cursor.

## Keep the active event log small

PostgreSQL `LISTEN/NOTIFY` wakes the matcher and delivery worker after commit. Pending work and delivery leases live in tables. On restart, reconnection or a missed notification, the worker polls for outstanding work. The default fallback interval is one second. The listener requires a session-preserving database connection.

The scheduler registers a bounded SQL job in the existing `pg_cron` coordinator. By default it moves eligible bus events older than seven days from `marie_scheduler.event_log` into `marie_scheduler.event_log_archive`, up to 10,000 rows per minute. An unmatched event becomes eligible after matching finishes. Unfinished deliveries, unresolved dead letters and affected active replays hold their events in the active log. Event lookup, duplicate detection and replay continue across the move. Scheduler jobs have their own lifecycle.

At the default schedule, the archive can move at most 10,000 rows per minute even when every batch finishes on time. For a sustained 500 newly eligible events per second, 30,000 rows become eligible each minute. Shorten the schedule and measure maintenance duration, backlog and scheduler latency at the expected volume.

Run a single maintenance batch in the scheduler database with this query.

```sql
SELECT marie_scheduler.event_bus_archive(now() - interval '7 days', 10000);
```

Revision 115 reserves the exact source forms `urn:marie:job:<organization UUID>` and `urn:marie:job:<organization UUID>:<tenant UUID>` for scheduler lifecycle events. Other job-prefixed sources keep their existing registrations. An upgrade stops and identifies the URI if an earlier producer already reserved that exact identity, so its history can be reconciled before enabling lifecycle events.

On an existing large installation, schema 106 replaces the source B-tree with a hash index and the scheduler installer takes table locks. Rehearse the upgrade against a representative copy and measure the lock window. The migration includes the name of the hash index that can be built concurrently before upgrading.

Set `archive.enabled: false` or explicitly set `event_bus.enabled: false` and restart the gateway to remove this schedule. This release retains the archive and delivery history indefinitely. Provision space for both. Existing addressed sensor events keep their independent cleanup policy.

## Verify an installation

Publish the same occurrence twice. Inspect one event ID, one live delivery and the duplicate receipt. For workflow and agent qualification, use a registered planner, an active reviewer account and the target fabric's deployed executor. Exercise incoming and outgoing signing with your actual receiver. Test the Studio owner/admin workflow with a real session.

Run PostgreSQL integration tests from the Marie-AI checkout against a disposable local server. Substitute its port for 55432. The fixtures create and drop temporary databases.

```bash
MARIE_EVENT_BUS_TEST_PORT=55432 .venv/bin/python -m pytest tests/events
```

Existing Studio and sensor streams continue to write addressed events. Before enrolling a large existing Studio stream, verify its cursor handles PostgreSQL's 64-bit event log position.
