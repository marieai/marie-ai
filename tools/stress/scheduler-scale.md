# Compare scheduler revisions with ten gateways

Run this recipe from the Marie-AI repository with Docker, Git, uv and the project Python test environment. Each workload size and gateway layout starts with a fresh PostgreSQL 17 server and etcd on loopback, temporary tenant credentials and ten independent HTTP gateway processes. By default every gateway subscribes to the same queue and competes for eight shared executor slots.

```bash
./stress-test.sh scheduler-scale --baseline dcfc8a48 --candidate 67c18d6e
```

For a new comparison, replace either revision with a local commit or branch name. The defaults are `--gateways 10 --capacity 8 --jobs 30 1000 --output-dir output/scheduler-scale`. Every invocation writes a new timestamped run directory. The runner resolves revisions to full commit IDs, creates temporary detached worktrees, and records which scheduler each gateway actually loaded, including the replacement process. Set `MARIE_STRESS_PYTHON` to use a preconfigured test interpreter directly.

## Workload

The first stage submits 30 HTTP jobs. The second submits 1,000. One accepted submission creates a three-node workflow. The second stage therefore checks 1,000 distinct workflows, 3,000 completed scheduler nodes, and 1,000 fixture effects **per layout**. The runner tests all-baseline, all-candidate and alternating baseline/candidate gateways. To run a single layout, add `--layouts candidate`.

Each failover case waits for all gateways to become healthy, submits work through every gateway and fills the shared slots. It kills a gateway holding active attempts, verifies recovery on the survivors, and restarts the victim. Each workflow suspends once and receives two wake requests. The database must show one accepted completion per node, one effect per workflow, and one routed delivery per wake pair. All slots must be available and all run and queue leases must be clear at drain.

The workload uses the production HTTP submission and event routes, schedulers, PostgreSQL state transitions and shared etcd ticket store. The executor transport, runtime-status store and effects come from the HA integration fixture. The workload exercises scheduler coordination and failover. The full production broker and model execution have separate qualification procedures.

The default `--traffic windowed` submits a batch, waits for all its suspensions, sends duplicate wakes, and waits for every completion before submitting the next batch. Use `--traffic rolling` to measure sustained work after the same failover and restart probe. The controller polls the outstanding workflow IDs together, wakes each suspension as it appears, and refills slots freed by completed workflows. Both modes use the same in-flight limit (32 at the default settings), round-robin HTTP submissions and durable checks. The limit counts workflows, each with three scheduler nodes.

```bash
./stress-test.sh scheduler-scale --traffic rolling --jobs 30 1000 --baseline dcfc8a48 --candidate HEAD
```

## Measure healthy capacity

Use `--workload capacity` to keep every gateway serving throughout the measured run. The executor fixture accepts work from the first submission. Rolling traffic refills completed workflows up to `--in-flight`, independently of the shared executor slots set by `--capacity`. Its default offered limit is four times the slot count. Fix the offered limit when comparing different slot counts. For example, to measure 1,000 independent jobs on ten active gateways:

```bash
./stress-test.sh scheduler-scale --workload capacity --job-shape single --jobs 1000 --gateways 10 --capacity 16 --in-flight 128 --layouts candidate --candidate HEAD
```

With `--job-shape single`, each HTTP submission runs one scheduler node. The report includes HTTP acceptance and enqueue-to-dispatch latency. The default `--job-shape suspension` runs three scheduler nodes, with one suspension and two wake deliveries per workflow. Here the continuation latency measures durable resume to dispatch. Healthy cases use exactly the original gateway processes and require zero recovered attempts or retries. The controller records the observed peak ticket usage, even when the offered workload uses fewer slots than configured.

To measure draining an existing backlog, pass `--workload capacity --job-shape single --traffic preloaded`. All gateways accept HTTP submissions at zero shared executor capacity. The controller verifies that every single-node job is durable and that no attempt, dispatch, or effect occurred. It then grants the configured slots and signals a deployment update to each gateway. `--in-flight` limits concurrent HTTP submissions during preload. All queued jobs are eligible after the grant.

The comparison table shows both combined workflows/s and preloaded drain jobs/s. The combined clock starts with the first HTTP request. The drain clock starts immediately before the shared capacity grant and includes the normal scheduler wakes. Both end at the controller’s observation of the last committed PostgreSQL completion. The JSON includes preload and drain durations and grant-to-completion latency percentiles.

Single-job capacity gateways inherit the scheduler timing defaults from their assigned revision. Each case records the resolved acquisition lease TTL, run lease TTL, run lease renewal interval and maintenance interval in seconds under `workload.topology[].scheduler_timings`. The comparison table lists these four values in that order. Earlier single-job runs used the suspension fixture’s 2/6/1/1-second settings and appear as `unrecorded` because their per-gateway receipts contain no timing measurement.

### Drain a branching DAG backlog

Use `--job-shape diamond` to submit a four-step executor DAG. The root releases
the left and right steps. The join depends on both. Each step commits one fenced
effect. The final audit verifies all four dependency edges of every DAG and
compares each parent's accepted terminal timestamp with its child's activation.

```bash
PYTEST_ADDOPTS='-o faulthandler_timeout=0' ./stress-test.sh scheduler-scale \
  --workload capacity --job-shape diamond --traffic preloaded \
  --jobs 100000 --gateways 10 --capacity 32 --in-flight 32 --lifecycle-events off \
  --candidate HEAD --layouts candidate
```

This command preloads 100,000 distinct DAGs, 400,000 steps and 400,000 dependency
edges on fresh PostgreSQL before granting any executor slots. The JSON records
`drain_dags_per_second`, `drain_jobs_per_second` (completed steps), and
`grant_to_completion_latency_seconds` (per DAG). Set
`MARIE_SCHEDULER_SCALE_PROFILE_SQL=1` to include statement statistics and
identify the profiled run when comparing timings. The pytest override disables
the global 180-second diagnostic thread dump for this long-running case. The
per-workload timeout still applies.

### Measure lifecycle publication

For `--workload capacity --job-shape single`, `--lifecycle-events on` enables the production gateway event router, the PostgreSQL notification channels, and scheduler lifecycle publication. The router permits ten concurrent deliveries and uses a one-second fallback poll. A passing case verifies one authenticated `scheduled`, `started`, and `completed` occurrence for every submitted DAG, including the queue, organization and CloudEvent identity. Setting `MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT=1` adds the optional `accepted` occurrence. The report records the phase counts.

```bash
./stress-test.sh scheduler-scale --workload capacity --job-shape single --lifecycle-events on \
  --traffic preloaded --jobs 1000 --gateways 10 --capacity 32 --in-flight 128 --layouts candidate
```

The default `off` disables lifecycle publication and the router for single-job cases and verifies there are zero job-lifecycle receipts. The comparison table shows earlier single-job reports as `unrecorded`. Those harnesses had no explicit mode and ran an idle router with a 20 ms poll while scheduler lifecycle publication was disabled. Use the same recorded mode and accepted-event setting when comparing throughput.

### Compare queue subscriptions

Healthy single-job runs accept `--queue-shards` with rolling or preloaded traffic. The default of one puts every gateway on `ha`. With ten gateways and five shards, gateways 0 and 5 subscribe to `ha-0`, 1 and 6 to `ha-1`, and so on. Every job still competes for the same `ha://single` executor and the same `--capacity` slots. Each HTTP request goes to the next gateway in rotation and uses its subscribed queue. The queue count must divide the gateway count with at least two gateways per queue.

```bash
for shards in 1 5; do
  ./stress-test.sh scheduler-scale --workload capacity --job-shape single --traffic preloaded \
    --jobs 1000 --gateways 10 --queue-shards "$shards" --capacity 32 --in-flight 128 \
    --layouts candidate --candidate HEAD
done
```

The comparison table includes the queue count. The case report lists each gateway’s live subscriptions, per-queue dispatch counts, and the number of jobs whose persisted queue, activation owner and dispatching gateway matched those subscriptions. It also verifies each stored tenant against the bearer token used to submit that job.

### Divide executor capacity between queues

Healthy single-job runs can model independent executor pools with `--executor-pools per-queue`. With ten gateways and five queues, each pair of subscribed gateways competes for its queue’s executor. Jobs on `ha-0` dispatch to `ha-0://single`, and each executor has its own etcd semaphore counter. The default `--executor-pools shared` keeps every queue on `ha://single`.

```bash
./stress-test.sh scheduler-scale --workload capacity --job-shape single --traffic preloaded \
  --jobs 1000 --gateways 10 --queue-shards 5 --executor-pools per-queue \
  --capacity 32 --in-flight 128 --layouts candidate
```

`--capacity` sets the total slots for either topology. Five pools divide 32 slots as 7, 7, 6, 6 and 6 in queue order. Each pool requires at least one slot. The report records the queue-to-executor mapping, per-executor dispatch counts, peak sampled ticket counts, final holders and available slots. Each dispatch must match the endpoint in the persisted job and the executor on its accepted attempt. Compare revisions using the same pool mode. Changing the mode measures a different contention workload.

## Compare results

Each comparison snapshots the controller, pytest configuration, service wrapper, gateway fixture and their repository-local test and HTTP-client helpers before starting the first arm. All arms use that private copy. Each gateway loads production code and SQL from its assigned revision, and the controller uses the first gateway’s production revision for its database setup. The snapshot is deleted at exit. The JSON records the repository-relative paths and SHA-256 digests in `harness_sha256`. When `harness_matches_revision` is false, reproducing the inputs requires the local changes listed in `harness_revision_mismatches`.

Older reports recorded startup hashes for a subset of files and reloaded the worker, pytest plugin, service wrapper and HTTP client between arms. They also loaded controller helpers and pytest settings from the first gateway’s checkout. Their reported hashes cannot establish that every arm used the same harness.

The runner prints the path to `comparison.json` and updates it after each case. To view one or more saved runs side by side, use the report command. It runs without starting services.

```bash
./stress-test.sh scheduler-scale --compare output/scheduler-scale/scale-*/comparison.json
```

Compare rows with the same workload, job shape, traffic mode, offered concurrency, submission count, gateway count, slot limit and controller version. Older reports use the failover workload with windowed suspension traffic. `workflows_per_second` counts completed HTTP jobs from the first submission through final drain. Gateway startup precedes that interval. Failover measurements include the owner kill, restart and recovery. `nodes_per_second` counts scheduler nodes over that same interval. `post_failover_workflows_per_second` covers the work after the initial workflows finish, including completion of the replacement gateway's probe. Windowed reports include time spent in each batch phase. Rolling reports include peak in-flight workflows and the number of refill submissions that overlapped outstanding workflows. A small stage may fit within one batch, leaving no opportunity to refill. Submission latency measures HTTP acceptance. Continuation latency measures durable resume to the next dispatch. The JSON also records per-gateway participation, sampled capacity, stage timings and recovery counts. Repeat the recipe under comparable host load before drawing a performance conclusion.

The suite records `service_isolation` and a `service_instance_id` for each case. The case owns both containers and its Docker network through cleanup. Older reports used one service pair across the matrix and retain that run order as a potential source of timing differences. To profile SQL in a separate run, set `MARIE_SCHEDULER_SCALE_PROFILE_SQL=1`. PostgreSQL then preloads `pg_stat_statements` with nested statement tracking. The suite records whether profiling was enabled. Each profiled case reports the 25 SQL statements with the highest cumulative execution time, identified by query ID, command, and relation or function names. Nested statement times can overlap their callers.

Healthy single-job reports include `ticket_observation` for the configured executor counters. A missed read records its transport status, reconnect count and blind interval. The case fails if the observer cannot recover within three reads or if its recovery gap exceeds 12 seconds. The comparison table labels cases with recovered sampling gaps. Final database, executor and capacity checks still apply. Failed cases retain diagnostic counts and exception locations in `comparison.json`.

The command returns a failure status when a case fails or skips. Private process logs and temporary checkouts are removed at the end. The Docker wrapper removes the containers, volumes and network carrying its run label. The result directory persists for comparison.

## Compare service storage

PostgreSQL and etcd use Docker-managed storage by default. Use `MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR` and `MARIE_SCHEDULER_TEST_ETCD_STORAGE_DIR` independently to place their data and WAL on existing writable, disk-backed directories. The wrapper creates a private directory per service and removes it after its containers stop. PostgreSQL uses the image's `postgres` user and its usual settings for fsync, synchronous commits, and full-page writes. etcd retains its default WAL fsync behavior.

For a split-device comparison, verify the backing disks and select the same parents for each revision.

```bash
findmnt -no SOURCE,MAJ:MIN -T /mnt/nvme-a/scheduler
findmnt -no SOURCE,MAJ:MIN -T /mnt/nvme-b/scheduler
lsblk -o NAME,MAJ:MIN,PKNAME
MARIE_SCHEDULER_TEST_POSTGRES_STORAGE_DIR=/mnt/nvme-a/scheduler \
MARIE_SCHEDULER_TEST_ETCD_STORAGE_DIR=/mnt/nvme-b/scheduler \
./stress-test.sh scheduler-scale --workload capacity --job-shape single --traffic preloaded \
  --jobs 1000 --gateways 10 --capacity 32 --in-flight 128 --layouts candidate --candidate HEAD
```

The suite and each provisioned case record the resolved parent and filesystem device major/minor for each host bind. `etcd_storage` identifies the etcd placement. `postgres_storage` appears when PostgreSQL uses a host bind. Each completed pytest session records `etcd_metrics_delta` across gateway startup, workload and shutdown. It includes Range and applied Txn counts and cumulative seconds, slow apply count, and WAL fsync count and cumulative seconds. Divide cumulative seconds by the matching count to get mean latency. A null delta means a metrics scrape was unavailable.

## Replicate the pg-boss backlog result

Use Node 22.12 or later, npm, and the same Docker host as the Marie trials. The reference uses pg-boss 12.38.0, ten worker loops, batches of 50, and 50,000 preloaded no-op jobs. Each repetition provisions fresh PostgreSQL and checks the number of unique callbacks, durable completions, and retries. The timer includes worker startup after preload and ends when PostgreSQL confirms the final completion. The output also includes bulk enqueue time and combined jobs/s. [Published workload](https://fabwaseem.com/blog/postgres-job-queue-pg-boss-vs-bullmq)

```bash
reference_dir=$(mktemp -d)
cp tools/stress/pg-boss-reference/{benchmark.mjs,package.json,package-lock.json} "$reference_dir/"
npm ci --ignore-scripts --no-audit --no-fund --prefix "$reference_dir"
for trial in 1 2 3; do
  tools/stress/with_scheduler_test_services.sh node "$reference_dir/benchmark.mjs" 50000 50 >> "$reference_dir/results.jsonl" || break
done
cat "$reference_dir/results.jsonl"
```

For the Marie comparison, measure both the preloaded drain and the rolling HTTP-to-completion rate. Run layouts sequentially on the same host. The fixture uses a fenced SQL effect in place of application work, alongside real PostgreSQL state transitions and shared etcd tickets. Keep the revisions, slot limit, offered concurrency, and service storage in the report.

```bash
for traffic in preloaded rolling; do
  ./stress-test.sh scheduler-scale --workload capacity --job-shape single --traffic "$traffic" \
    --gateways 10 --capacity 32 --in-flight 128 --jobs 1000 --layouts baseline candidate mixed \
    --baseline 67c18d6e --candidate HEAD || break
done
```

For a 50,000-job Marie backlog with the same ten gateway processes, preload through 32 concurrent HTTP requests. The grant opens 32 executor slots after the complete backlog is durable. Each completion still includes the fenced executor effect. Use an explicit scheduler revision for saved comparisons.

```bash
./stress-test.sh scheduler-scale --workload capacity --job-shape single --traffic preloaded \
  --gateways 10 --queue-shards 1 --capacity 32 --in-flight 32 --jobs 50000 \
  --lifecycle-events off --layouts candidate --baseline 67c18d6e --candidate HEAD
```

To include the gateway lifecycle events in a production-style comparison, repeat with `--lifecycle-events on`. Record each mode separately. Every passing enabled run requires exactly one scheduled, started and completed occurrence per job.

Track the 1,000 completed jobs/s target against each saved case. The percent below uses first HTTP submission through last committed completion. The drain column uses the capacity grant as its start. A failed correctness audit has no qualifying rate.

```bash
jq -r 'select(.job_shape=="single") | .run_id as $run | .cases[] |
  [$run,.layout,.submissions,.passed,.workload.completed_jobs,
   .workload.workflows_per_second,.workload.drain_jobs_per_second,
   (if .passed then (.workload.workflows_per_second / 1000 * 100) else null end)] | @tsv' \
  output/scheduler-scale/scale-*/comparison.json
```
