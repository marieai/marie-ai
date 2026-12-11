---
title: Benchmark scheduler capacity
sidebar_position: 15
---

# Benchmark scheduler capacity

Measure how many submitted workflows reach a durable completion under a specified executor slot limit. The repository runner starts fresh PostgreSQL and etcd services for each case, creates detached checkouts for the named revisions and starts independent gateway processes. Use a host with Docker, Git, the Marie AI Python test environment and `jq`.

## Measure a 30-job backlog

Run from the repository root. The two gateways share one queue and four slots. Each HTTP submission creates a single-node DAG. Eight requests at a time can submit work while executor capacity is zero. The harness checks that all 30 jobs are durable with zero dispatches, attempts and effects before it grants the four slots.

```bash
results=$(mktemp -d)
MARIE_STRESS_PYTHON="$PWD/.venv/bin/python" ./stress-test.sh scheduler-scale \
  --baseline HEAD --candidate HEAD --layouts candidate \
  --workload capacity --job-shape single --traffic preloaded \
  --jobs 30 --gateways 2 --capacity 4 --in-flight 8 --lifecycle-events off \
  --output-dir "$results"
```

Inspect the report in the directory printed by the command. Each invocation creates a new `scale-*` directory. With the fresh results directory above, the following commands select just this case.

```bash
./stress-test.sh scheduler-scale --compare "$results"/scale-*/comparison.json
jq '.cases[] | {passed, submissions, counts: (.workload |
    {completed_dags, completed_jobs, accepted_terminal_attempts, effects}),
    capacity: (.workload | {capacity_limit, peak_observed_tickets,
    final_available_capacity, final_run_or_queue_leases}),
    rate: (.workload | {workload_seconds, drain_seconds,
    workflows_per_second, nodes_per_second, drain_jobs_per_second})}' \
  "$results"/scale-*/comparison.json
```

A passing case has 30 completed DAGs, 30 completed nodes, 30 accepted terminal attempts and 30 fixture effects. Check `passed`, verify the final lease count is zero and ensure all four slots returned. Retain failed cases with their diagnostics. A rate from an incomplete run does not establish capacity.

| Report field | Numerator | Interval |
| --- | --- | --- |
| `workflows_per_second` | Completed DAGs | First submission through the controller's observation of the final committed completion |
| `nodes_per_second` | Completed scheduler jobs (DAG nodes) | Same end-to-end interval |
| `drain_jobs_per_second` | Completed scheduler jobs | Just before the shared slot grant through the final observed completion, for preloaded traffic |
| `drain_dags_per_second` | Completed DAGs | Same drain interval |
| `submission_latency_seconds` | Per-request HTTP acceptance latency | From request to acknowledgment, in seconds in JSON and milliseconds in the comparison table |

For example, one run of the command above observed 30 completions over 0.392 seconds end to end (76.46 workflows/s) and 0.334 seconds after the capacity grant (89.75 jobs/s). The sampled peak was four tickets. This short run checks the clocks and the completion audit. It does not estimate production OCR throughput. The executor transport and SQL business effect are controlled fixtures. Gateway HTTP submission, PostgreSQL transitions and etcd tickets run against the real services.

## Compare workloads or revisions

Use `--baseline <commit> --candidate <commit> --layouts baseline candidate` with locally available revisions to compare scheduler versions. Keep the same host load, CPU allocation, storage placement, job shape, traffic, gateway count, slot count, queue subscriptions, lifecycle publication and offered concurrency across trials. Save the JSON with the revision hashes, harness SHA-256 values, topology, actual completion counts and ticket observations. Use multiple repetitions before interpreting a timing difference.

- **Rolling traffic** refills completed workflows up to `--in-flight`. With preloaded traffic this flag controls concurrent HTTP submissions during preload. Executor capacity always comes from `--capacity`.
- **Diamond DAGs** have a root, two branches and a join. A workload of 30 DAGs checks 120 completed jobs and 120 dependency edges. Use DAG/s when reporting whole workflows and jobs/s when reporting individual steps.
- **Suspension and failover** use three-node workflows, synthetic checkpoints and duplicate wakes. The failover clock includes the owner loss, recovery and replacement. For the small fault-injection exercise, see [Qualify gateway failover](./gateway-failover.md).

Run `./stress-test.sh scheduler-scale --help` for supported combinations. The checkout's `tools/stress/scheduler-scale.md` includes larger trials, sharded queues, separate executor pools and SQL profiling.
