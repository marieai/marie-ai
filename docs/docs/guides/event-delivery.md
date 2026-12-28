---
title: Register a target and recover a delivery
description: Publish a CloudEvent, trace one failed HTTPS delivery, and redrive it without repeating the receiver's export.
---

A publisher can get an `accepted` receipt while its receiver is still offline. Follow one document export from the publisher’s receipt to the receiver’s database. The receiver will commit the export and return HTTP 503. After repair, the same delivery will succeed with one export on file.

## Prepare the receiver

Use a test organization, a gateway with the event bus and delivery worker running, and an empty SQLite database. The commands use Bash, curl, jq, the Marie Python environment and a trusted operator connection to the scheduler database (for example, via `PGSERVICE`). The operator CLI and gateway workers must share the `event-webhook-master-key` file created by `marie gateway-key --bootstrap`. Give the operator and the receiver a **separate**, shared UTF-8 signing secret of 16–4096 bytes.

On the receiver host, save the [Python receiver](/examples/export_receiver.py) as `export_receiver.py`. Start it with a mounted signing secret. Set up an HTTPS endpoint on port 443 that forwards `/exports` to this loopback process. Its hostname must resolve exclusively to public addresses and its certificate must be trusted by the worker. The worker follows no redirects. For a loopback-only exercise, use [Test a receiver after a lost reply](../getting-started/job-management/durable-execution.mdx#test-a-receiver-after-a-lost-reply).

```bash
SIGNING_FILE=/run/credentials/export-signing
python3 export_receiver.py --database exports.sqlite --signing-key-file "$SIGNING_FILE" --withhold-ack
```

## Register the destination and create a subscription

In an operator shell, set the two URLs and secret mount for your deployment. As an administrator in the test organization, open **Automation → Event subscriptions → Application access → New event credential** in Studio. Save the credential UUID and the one-time `mev_` bearer token. Use the UUID below. Keep the generated principal UUID if you edit the grant later. The grant reserves the exact publisher source and sets the complete permission list for this exercise key.

```bash
GATEWAY=https://gateway.example
RECEIVER_URL=https://receiver.example/exports
SIGNING_FILE=/run/credentials/export-signing
read -rp 'Test organization UUID: ' ORG
read -rp 'Event credential UUID: ' KEY_ID
PRINCIPAL=$(python -c 'import uuid; print(uuid.uuid4())')
SOURCE="urn:marie:organization:$ORG:export-drill"

python -m marie.events.manage_access grant \
  --organization-id "$ORG" --principal-id "$PRINCIPAL" --key-id "$KEY_ID" \
  --scope events:publish --source "$SOURCE" --scope events:rules:write \
  --scope events:read --scope events:deliveries:write

jq -nc --arg url "$RECEIVER_URL" '{type:"http",url:$url}' |
  python -m marie.events.admin --organization-id "$ORG" \
    target put export-drill - --signing-key-fd 3 3<"$SIGNING_FILE"
```

Use the **bearer value** of that key for the remaining gateway calls. The grant supplies the organization. The rule maps the CloudEvent’s `data` object to the request body. Zero automatic retries makes the first 503 visible in the dead-letter list.

```bash
read -rsp 'Event credential bearer: ' event_token
echo
api() {
  printf 'Authorization: Bearer %s\n' "$event_token" |
    curl --silent --show-error --fail-with-body --header @- "$@"
}
rule=$(jq -nc --arg source "$SOURCE" '{
  name:"Export delivery drill", enabled:true,
  pattern:{source:[$source],type:["ai.marie.export.requested.v1"]},
  targets:[{id:"export",type:"http",binding:"export-drill",input_path:"$.data",
            retry:{max_retries:0}}]
}')
rule_id=$(api -H 'Content-Type: application/json' --data "$rule" \
  "$GATEWAY/api/events/rules" | jq -er .id)
```

The gateway pins the destination registration and configuration digest when it saves the rule. Create the rule before publishing.

## Publish one event and find its delivery

Generate the occurrence ID once. Keep the entire envelope for a publisher retry.

```bash
occurrence=$(python -c 'import uuid; print(uuid.uuid4())')
event=$(jq -nc --arg src "$SOURCE" --arg id "$occurrence" '{
  specversion:"1.0",source:$src,id:$id,type:"ai.marie.export.requested.v1",
  subject:"invoice-7",data:{document_id:"invoice-7",revision:3}
}')
publish() {
  api -H 'Content-Type: application/cloudevents+json' --data "$event" \
    "$GATEWAY/api/events/put"
}
receipt=$(publish)
jq '{status,source,id,event_id,event_log_id}' <<<"$receipt"
event_id=$(jq -er .event_id <<<"$receipt")
publish | jq '{status,event_id,event_log_id}'
```

Within the organization, the CloudEvent’s `source` and `id` identify the producer’s occurrence. Marie assigns it an `event_id` UUID and an integer `event_log_id`. Expect `accepted`, then `duplicate`, with the same UUID and log position. Changing the content while keeping that source and occurrence ID produces HTTP 409. Matching and dispatch run asynchronously. Repeat this lookup until the rule’s delivery shows `dead`.

```bash
trace() { api "$GATEWAY/api/events/events/$event_id"; }
trace | jq --arg r "$rule_id" '.deliveries[] | select(.rule_id == $r) |
  {id,event_id,rule_id,revision,target_id,status,target_code,exhausted_limit}'
api "$GATEWAY/api/events/rules/$rule_id" | jq '{id,name,revision,pattern,targets}'
delivery_id=$(trace | jq -er --arg r "$rule_id" \
  '.deliveries[] | select(.rule_id == $r and .status == "dead") | .id')
```

The delivery’s `id` is the UUID sent to the receiver in `X-Marie-Delivery-Id`. Its `target_code` is `"503"` and `exhausted_limit` is `"attempts"`. The same row appears in `GET /api/events/dead-letters?rule_id=<rule UUID>`. The receiver has already committed one export. From the directory containing its database, inspect the saved business receipt. Run this again after redrive to compare.

```bash
python3 - <<'PY'
import sqlite3
with sqlite3.connect("exports.sqlite") as db:
    print(db.execute("SELECT id, document_id, revision FROM exports").fetchall())
    for (receipt,) in db.execute("SELECT receipt FROM receipts"):
        print(receipt.decode())
PY
```

## Repair the receiver and redrive

Stop the example receiver with Ctrl+C. Restart it in the same directory with the same key and database, this time allowing the acknowledgment.

```bash
python3 export_receiver.py --database exports.sqlite --signing-key-file "$SIGNING_FILE"
```

In the operator shell, send a redrive request and repeat it with the same bearer and request ID. Redrive opens a fresh retry window for the existing delivery. Both responses contain the same delivery ID, `status: "pending"` and request ID. That is the recorded redrive action. Read the delivery to see its current state.

```bash
repair=$(jq -nc --arg id "$delivery_id" '{delivery_id:$id,request_id:"export-repair-1"}')
redrive() {
  api -H 'Content-Type: application/json' --data "$repair" \
    "$GATEWAY/api/events/dead-letters/redrive"
}
redrive | jq .
redrive | jq .
api "$GATEWAY/api/events/deliveries/$delivery_id" | jq \
  '{id,event_id,status,total_attempts,attempt_history,dispositions,receipt}'
```

Repeat the GET until `succeeded`. Expect two attempt records, one redrive disposition carrying `request_id: "export-repair-1"`, and one receiver-side export. The first attempt ended `dead` with target code 503. The second obtained HTTP 200. Marie’s HTTP receipt records `delivery_id` and HTTP `status`. The receiver keeps the original `export_id` in SQLite.

### When to use replay

To preview historical matches, use the **log position** from publication as both bounds of an inclusive range. A dry run has no delivery side effects.

```bash
pos=$(jq -er .event_log_id <<<"$receipt")
preview=$(jq -nc --argjson pos "$pos" '{from:$pos,to:$pos,dry_run:true}')
api -H 'Content-Type: application/json' --data "$preview" \
  "$GATEWAY/api/events/rules/$rule_id/replay" | jq '{matched,sample}'
```

Expect one match. An intentional replay takes a new `request_id` in place of `dry_run`, pins the current rule revision and creates fresh delivery IDs. This example receiver would create a second export for a fresh delivery. Use redrive to recover the original failed call. To fill missing live deliveries across a range, set `dedupe_against_original: true` on the replay. A failed input mapping requires a corrected rule and a replay because the original delivery keeps its pinned mapping.
