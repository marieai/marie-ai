---
sidebar_position: 5
title: gRPC Event Streaming
description: Real-time event streaming with gRPC bidirectional streaming
---

# gRPC Event Streaming

Use the bidirectional gRPC stream to receive event-bus deliveries for an authorized organization or platform fabric.

## Features

| Feature | Description |
|---------|-------------|
| **Acknowledgments** | The gateway retries unacknowledged stream messages up to its configured limit |
| **Server-side filtering** | Filter by topic, event type, source, job ID |
| **Connection multiplexing** | Multiple subscriptions per connection |
| **Replay support** | Read recent events retained in the connected gateway’s in-memory topic buffer |
| **Backpressure signaling** | Server signals when client should slow down |

## Architecture

1. The producer records a scoped CloudEvent in the same PostgreSQL transaction as its state change.
2. A matching event-bus rule creates a durable delivery for the configured `grpc_stream` binding. A worker on the binding's fabric claims it and signals listening gateways through PostgreSQL.
3. Each gateway loads the stored delivery and checks the binding and subscriber's access before forwarding it. Stream acknowledgments track clients independently of the worker's live handoff receipt.

The replay buffer belongs to one gateway process. A gateway restart clears its buffer. The event bus retains delivery history and supports authorized replay.

## Configuration

Enable the event bus and the gRPC destination in the gateway configuration.

```yaml
event_bus:
  enabled: true
toast:
  grpc:
    enabled: true
    broker:
      # Ring buffer size per topic (events kept for replay)
      replay_size: 200

      # Max unacknowledged events per subscription
      max_in_flight: 100

      # Seconds before unacked event is redelivered
      ack_timeout_s: 30.0

      # Server heartbeat interval
      heartbeat_interval_s: 15.0

      # Delay between redelivery checks
      redelivery_delay_s: 5.0

      # Emit backpressure signal at this % of max_in_flight
      backpressure_threshold_pct: 80

      # Max redelivery attempts before dropping event
      max_redelivery_attempts: 5
```

For organization events, an operator provisions a messaging target in the organization's registry. For example, the following spec binds an alias to the stream on the `east` fabric.

```json
{"type": "messaging", "transport": "grpc_stream", "fabric_group_id": "east"}
```

Select this alias as a rule target, for example `{"id":"live","type":"messaging","binding":"organization-stream"}` for an alias named `organization-stream`. The default event payload is the CloudEvent's `data`. A rule input mapping can select a different payload. For platform occurrences, the gateway installs the configured platform subscription for its fabric.

| Topic | Required bearer |
|-------|-----------------|
| `organization:<organization UUID>` | An active organization event credential (`mev_`) with `events:read` for the same organization. |
| `platform:<fabric ID>` | An active deployment credential with `runtime-observability` and that fabric in `allowed_fabrics`. |

The `*` topic covers events the bearer can read. Exact topics and wildcard subscriptions use the same ownership checks.

## Monitoring

### Health Check

The EventStreamService registers with gRPC health checking:

```bash
# Check service health
grpcurl -plaintext localhost:51001 grpc.health.v1.Health/Check

# Check specific service
grpcurl -plaintext -d '{"service": "marieai.events.EventStreamService"}' \
  localhost:51001 grpc.health.v1.Health/Check
```

Expected response:
```json
{
  "status": "SERVING"
}
```

### Broker Statistics

Access broker stats via the gateway's internal API or logging:

```python
from marie.messaging.grpc_event_broker import GrpcEventBroker

# Get stats programmatically
stats = broker.stats()
print(stats)
# {
#   "connections": 3,
#   "subscriptions": 5,
#   "topics": 10,
#   "in_flight_events": 42,
#   "topic_stats": {
#     "platform:east": {"head": 1500, "buffered": 200},
#     ...
#   }
# }
```

### Key Metrics to Monitor

| Metric | Description | Alert Threshold |
|--------|-------------|-----------------|
| `connections` | Active gRPC connections | Sudden drops indicate client issues |
| `subscriptions` | Active subscriptions | Should match expected clients |
| `in_flight_events` | Events awaiting acknowledgment | > 80% of max_in_flight indicates slow consumers |
| `topic_stats[topic].buffered` | Events in replay buffer | Near replay_size means old events being dropped |

### Logging

Key log messages to monitor:

```
# Connection lifecycle
INFO  - New event stream connection: <connection_id>
INFO  - Connection closed: <connection_id>

# Subscription lifecycle
INFO  - Subscription created: <subscription_id> topics={...}
INFO  - Subscription removed: <subscription_id>

# Issues to watch
WARN  - Queue full for subscription <id>, event dropped
WARN  - Event <ack_id> dropped after 5 attempts
WARN  - gRPC auth failed: invalid or missing token
```

### Log Levels

Set logging level for the messaging module:

```python
import logging
logging.getLogger('marie.messaging').setLevel(logging.DEBUG)
```

Or via environment:
```bash
export MARIE_LOG_LEVEL=DEBUG
```

## Testing with grpcurl

### List Services

```bash
grpcurl -plaintext localhost:51001 list
# marieai.events.EventStreamService
# grpc.health.v1.Health
# ...
```

### Describe Service

```bash
grpcurl -plaintext localhost:51001 describe marieai.events.EventStreamService
```

### Subscribe to Events

Set `ORGANIZATION_ID` to the organization UUID and `EVENT_TOKEN` to its event-read credential. Query the gateway’s topic buffer on a local connection.

```bash
# Get replay buffer for a topic
grpcurl -plaintext \
  -d "{\"topic\":\"organization:${ORGANIZATION_ID}\",\"from_sequence_num\":0,\"max_events\":10}" \
  -H "authorization: Bearer ${EVENT_TOKEN}" \
  localhost:51001 marieai.events.EventStreamService/GetReplayBuffer
```

### Python Test Client

```python
import asyncio
import os

import grpc
from marie.proto import event_stream_pb2 as pb2
from marie.proto import event_stream_pb2_grpc

async def test_subscription():
    async with grpc.aio.insecure_channel('localhost:51001') as channel:
        stub = event_stream_pb2_grpc.EventStreamServiceStub(channel)

        # Create metadata with auth
        metadata = [('authorization', f"Bearer {os.environ['EVENT_TOKEN']}")]

        # Start bidirectional stream
        stream = stub.StreamEvents(metadata=metadata)

        # Send subscribe request
        await stream.write(pb2.ClientMessage(
            subscribe=pb2.SubscribeRequest(
                subscription_id='test-sub-1',
                topics=[f"organization:{os.environ['ORGANIZATION_ID']}"],
            )
        ))

        # Read events
        async for msg in stream:
            if msg.HasField('event'):
                print(f"Event: {msg.event.event.event}")
                print(f"  ID: {msg.event.event.id}")
                print(f"  Payload: {msg.event.event.payload}")

                # Acknowledge
                await stream.write(pb2.ClientMessage(
                    ack=pb2.AckMessage(
                        subscription_id='test-sub-1',
                        individual=pb2.IndividualAck(ack_ids=[msg.event.ack_id])
                    )
                ))
            elif msg.HasField('heartbeat'):
                print(f"Heartbeat: {msg.heartbeat.timestamp}")

asyncio.run(test_subscription())
```

## Troubleshooting

### Connection Issues

**Symptom:** Client can't connect to EventStreamService

**Checks:**
1. Verify service is registered: `grpcurl -plaintext localhost:51001 list`
2. Check health: `grpcurl -plaintext localhost:51001 grpc.health.v1.Health/Check`
3. Verify `event_bus.enabled` and `toast.grpc.enabled` in the gateway config
4. Check gateway logs for registration message

### Authentication Failures

Supply `authorization: Bearer <token>` in gRPC metadata. For a organization stream, check the current Studio event-read grant for the organization. For a platform stream, check the deployment credential's fabric and runtime observability scope.

### Events missing from a subscription

1. Confirm the occurrence matched an enabled rule with a `grpc_stream` target in its scope.
2. Inspect the delivery status and fabric. A successful handoff records the worker's PostgreSQL notification. An active gateway connection is required for a client to receive a live event.
3. Check the requested topic, event names and filters against the occurrence.
4. Check the client's acknowledgments, gateway replay window and backpressure signals.

### High Redelivery Rate

**Symptom:** Many redelivery attempts in logs

**Causes:**
1. Client not acknowledging events fast enough
2. Network issues causing connection drops
3. `ack_timeout_s` too short for client processing time

**Solutions:**
1. Enable auto-ack in client with batching
2. Increase `ack_timeout_s`
3. Check client-side processing latency

### Memory Usage Growing

**Symptom:** Gateway memory increases over time

**Checks:**
1. Number of active connections (should be bounded)
2. `in_flight_events` count (high = slow consumers)
3. `replay_size` setting (larger = more memory per topic)

**Solutions:**
1. Set reasonable `max_redelivery_attempts` to drop stuck events
2. Reduce `replay_size` if replay isn't needed
3. Investigate slow consumers

## Protocol Reference

### Message Types

#### Client → Server

| Message | Purpose |
|---------|---------|
| `SubscribeRequest` | Create subscription with topic/event filters |
| `UnsubscribeRequest` | Remove subscription |
| `AckMessage` | Acknowledge events (individual or cumulative) |
| `ClientHeartbeat` | Keep connection alive |
| `FilterUpdate` | Update subscription filters dynamically |

#### Server → Client

| Message | Purpose |
|---------|---------|
| `EventEnvelope` | Event with ack_id and sequence_num |
| `SubscriptionConfirm` | Confirms subscription created |
| `UnsubscriptionConfirm` | Confirms subscription removed |
| `ServerHeartbeat` | Connection alive, includes topic heads |
| `ErrorMessage` | Error with code and details |
| `BackpressureSignal` | Slow down, too many pending acks |

### Error Codes

| Code | Meaning |
|------|---------|
| `ERROR_UNKNOWN` | Unknown error |
| `ERROR_INVALID_SUBSCRIPTION` | Subscription ID not found |
| `ERROR_TOPIC_NOT_FOUND` | Topic doesn't exist |
| `ERROR_AUTHENTICATION_FAILED` | Invalid or missing API key |
| `ERROR_RATE_LIMITED` | Too many requests |
| `ERROR_INTERNAL` | Internal server error |

## Migration from SSE

Enable the gRPC transport and select a scoped rule binding. Connect a bidirectional gRPC client with an authorized bearer and subscribe to the organization or platform topic. Acknowledge each live event using its `ack_id` and use `sequence_num` to resume within the gateway’s replay window.
