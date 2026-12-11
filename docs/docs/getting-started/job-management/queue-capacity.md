---
title: Queue subscriptions and executor capacity
description: Diagnose a ready, high-priority job that is waiting for a consumer or a matching executor slot.
sidebar_position: 4.2
---

A job can dispatch when a scheduler consumes its queue, its dependencies and start time allow execution, and its mapped executor has a free slot. Raising priority changes the order among eligible jobs. It cannot create a slot on the required executor.

## Select the queues a gateway consumes

Set `queue_names` in the gateway's `job_scheduler_kwargs`. The following fragment limits one scheduler to the `extract` and `kb_indexing` queues.

```yaml
job_scheduler_kwargs:
  queue_names: [extract, kb_indexing]
```

Omit the setting to consume all queues, including queues registered later. An explicit empty list, null or scalar fails validation. A gateway can register a queue and submit work to it even when its scheduler consumes a different set. To dedicate gateways to different queues, configure disjoint lists on every participating consumer. A consumer in all-queues mode can pick up work from either set. Drain and restart a gateway to change its subscriptions.

## Trace a high-priority job

Suppose a ready job in queue `extract` at priority 100 requires `agent_executor://agent/execute`. Check a gateway that should serve the job. Set `GATEWAY_URL`, `FABRIC_GROUP_ID` and `MARIE_TOKEN` for a credential with runtime observability access to that fabric.

```bash
curl -fsSG "$GATEWAY_URL/api/debug" \
  -H "Authorization: Bearer $MARIE_TOKEN" \
  --data-urlencode "fabric_group_id=$FABRIC_GROUP_ID" |
  jq '.result.scheduler_info | {queue_scope, subscribed_queues, known_queues}'

curl -fsS "$GATEWAY_URL/api/capacity" -H "Authorization: Bearer $MARIE_TOKEN" |
  jq '.result.slots[] | select(.name == "agent_executor") |
      {name, capacity, used, available}'
```

| Observation | How to interpret it |
| --- | --- |
| `known_queues` includes `extract`, but `queue_scope="restricted"` and `subscribed_queues=["kb_indexing"]` | This gateway can know the queue without consuming it. Find a gateway that subscribes to `extract` or reports `queue_scope="all"` and `subscribed_queues=null`. |
| A subscribed gateway reports `{"name":"agent_executor","capacity":1,"used":1,"available":0}` | The worker slot is occupied. Free slots on an OCR executor cannot run this agent job. |
| The same slot later reports `used: 0`, `available: 1` | The ready job can compete for that slot. At equal eligibility it ranks ahead of lower-priority jobs for the executor. |
| No slot row matches | Check executor registration and the endpoint mapping on the fabric before changing priority. |

Queue subscriptions also scope expired-run recovery. An active job with an expired lease can remain active while no scheduler consumes its queue. Queue assignment alone reserves no worker capacity. See how the scheduler compares jobs at the same manual priority in the [SLA priority example](../../extract/sla.md#priority-strategy). For fleet cutover and SQL validation, see the [queue isolation runbook](https://github.com/marieai/marie-ai/blob/b5dd39d2cc936eaf101d1dcd670bb4fb1b630785/docs/scheduler/queue-consumer-isolation.md).
