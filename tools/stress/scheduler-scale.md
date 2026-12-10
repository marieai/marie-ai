# Compare scheduler revisions with ten gateways

Run this recipe from the Marie-AI repository with Docker, Git, uv and the project Python test environment. It starts a disposable PostgreSQL 17 server and etcd on loopback, generates temporary tenant credentials, and starts ten independent HTTP gateway processes. Each gateway shares the same queue and competes for the same eight executor slots.

```bash
./stress-test.sh scheduler-scale --baseline dcfc8a48 --candidate 67c18d6e
```

For a new comparison, replace either revision with a local commit or branch name. The defaults are `--gateways 10 --capacity 8 --jobs 30 1000 --output-dir output/scheduler-scale`. Every invocation writes a new timestamped run directory. The runner resolves revisions to full commit IDs, creates temporary detached worktrees, and records which scheduler each gateway actually loaded, including the replacement process. Set `MARIE_STRESS_PYTHON` to use a preconfigured test interpreter directly.

## Workload

The first stage submits 30 HTTP jobs. The second submits 1,000. One accepted submission creates a three-node workflow. The second stage therefore checks 1,000 distinct workflows, 3,000 completed scheduler nodes, and 1,000 fixture effects **per layout**. The runner tests all-baseline, all-candidate and alternating baseline/candidate gateways. To run a single layout, add `--layouts candidate`.

Each case waits for all gateways to become healthy, submits work through every gateway and fills the shared slots. It kills a gateway holding active attempts, verifies recovery on the survivors, and restarts the victim. Each workflow suspends once and receives two wake requests. The database must show one accepted completion per node, one effect per workflow, and one routed delivery per wake pair. All slots must be available and all run and queue leases must be clear at drain.

The workload uses the production HTTP submission and event routes, schedulers, PostgreSQL state transitions and shared etcd ticket store. The executor transport, runtime-status store and effects come from the HA integration fixture. The workload exercises scheduler coordination and failover. The full production broker and model execution have separate qualification procedures.

## Compare results

The runner prints the path to `comparison.json` and updates it after each case. To view one or more saved runs side by side, use the report command. It runs without starting services.

```bash
./stress-test.sh scheduler-scale --compare output/scheduler-scale/scale-*/comparison.json
```

Compare rows with the same workload size, gateway count, slot limit and controller version. `workflows_per_second` counts completed HTTP jobs from the first submission through final drain. It includes the owner kill, restart and recovery, and excludes initial gateway startup. `nodes_per_second` counts scheduler nodes over that same interval. Submission latency measures HTTP acceptance. Continuation latency measures durable resume to the next dispatch. The JSON also records per-gateway participation, sampled capacity, stage timings and recovery counts. Repeat the recipe under comparable host load before drawing a performance conclusion.

The command returns a failure status when a case fails or skips. Private process logs and temporary checkouts are removed at the end. The Docker wrapper removes the containers, volumes and network carrying its run label. The result directory persists for comparison.
