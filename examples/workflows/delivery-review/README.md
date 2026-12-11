# Review a delivery notice with agents

Delivery DN-104 was due on March 14 with three cartons. Two arrived on March 15. These examples give a scheduled agent that text and let you inspect what it returns.

| Workflow | What to look for |
| --- | --- |
| `delivery-summary` | One agent returns a sentence identifying DN-104, the missing carton and the late arrival. |
| `parallel-delivery-review` | After the start node, two agent jobs can run independently. One reports a shortage of one carton. The other reports a delay of one day. The final node waits for both. Read each finding on its agent job. |

## Import and run in Studio

Start the development workspace with `./dev.sh` from the platform checkout. Choose a Runtime Fabric with a running `agent_executor` and a configured text model. Each agent node is an **Executor** node targeting `agent_executor://agent/execute`. The prompt is in `definition.params.task`. The examples set `store_response: true` to save the final answer as `output.text` on the job. [Developer bootstrap](../../../docs/runbooks/developer-bootstrap.md)

1. From the platform checkout, package the two plans for Studio.

   ```sh
   tar -czf /tmp/delivery-review.blueprint -C examples/workflows/delivery-review \
     blueprint.yaml delivery-summary.json parallel-delivery-review.json
   ```

2. In Studio’s **Blueprints** page, choose **Upload package**, select `/tmp/delivery-review.blueprint`, and choose **Import into workspace**. The blueprint skips existing plans with these names on a repeat import.
3. Open **Query Plans**, select `delivery-summary`, publish it to the Runtime Fabric, and choose **Execute**. In the workflow runs **Jobs** list, select the completed agent job and open **Data → Output** to read its `text`. Repeat with `parallel-delivery-review` to see both branch results. Actual overlap depends on available executor slots.
4. To try another notice, edit the agent tasks in your copy of the plan. Each branch has its own copy of the notice. A dependency controls execution order. The final node adds no text to the two findings.

## Reuse the agent as a prefab

On the **Prefabs** page, choose **Import Prefab** and select [carrier-follow-up.prefab.json](carrier-follow-up.prefab.json). In the query-plan editor’s prefab palette, drag **Draft a carrier follow-up** onto the canvas. Use it by itself or connect it after the parallel review. Set its task to the facts you want the agent to use. It returns a draft question asking when the missing carton will arrive.

## Register a development agent worker

The blank bootstrap supplies the gateway and Studio. If the fabric has no agent worker, add this executor to its Marie flow. Set `DELIVERY_MODEL` to a model served by your OpenAI-compatible endpoint and `DELIVERY_MODEL_URL` to the base URL reachable **from the worker**. A worker running on the development host can use `http://127.0.0.1:4010/v1` for the local service. A container needs the service address on its network. Supply the provider credential through the worker’s `OPENAI_API_KEY` environment variable.

```yaml
executors:
  - name: agent_executor
    uses:
      jtype: AgentExecutor
      py_modules:
        - marie.executor.agent.agent_executor
      with:
        tools: []
        backend_config:
          model: ${{ ENV.DELIVERY_MODEL }}
          base_url: ${{ ENV.DELIVERY_MODEL_URL }}
```

Start or redeploy the flow, then select its fabric in Studio. A deployment using a Firecracker worker can run the same text tasks. [Firecracker registration](../../../deploy/firecracker/README.md#configure-the-deployment)

To try the plans in a Marie development checkout before connecting a model, run the two examples with the scripted test model. This exercises the planner, gateway payload, agent executor, and job output.

```sh
.venv/bin/python -m pytest -q --confcutdir=tests/integration \
  tests/integration/agent/test_delivery_review_examples.py -k receive_their_scheduled_prompts
```

## Resume checkpoint — December 11, 2026

**Resume by running the examples from Studio on the target development fabric with its configured text model.** Deploy a gateway and an agent worker built with the Marie AI changes below. Use a runtime bundle that includes the Studio chart fix. [Developer bootstrap runbook](../../../docs/runbooks/developer-bootstrap.md)

| Repository and branch | Commit | What it supplies |
| --- | --- | --- |
| `marie-ai` · `design/strands-agent-migration` | `67b74601` | Separate job IDs for each submission of a published JSON plan, with stable IDs on a retry. |
| Same branch | `aca64394` | The agent worker saves the final reply to job history when the step requests `store_response`. |
| Same branch | `e5568de6` | Root `./dev.sh` symlink, both example DAGs, the prefab, and their integration tests. |
| `marie-studio` · `main` | `50100e45` | The Helm chart directs blueprint uploads to the writable Studio data volume at `/data/blueprints/uploaded`. |

Studio imported the blueprint twice in an isolated Kubernetes workspace and kept the same two plan IDs. The prefab appeared in the palette, and a canvas save preserved the agent prompts and dependencies. On disposable PostgreSQL, two submissions of the parallel plan completed eight distinct jobs and retained all four agent answers. All four example prompts also returned answers through the local mock model. The targeted suites passed 43 tests.

### Continue on another machine

These commits were local to the development host at the checkpoint. For fresh checkouts, set `MARIE_DEV_HOST` to that host’s SSH alias and run the following from the directory that will contain both repositories. For an existing checkout, switch to its branch listed above, fetch that branch from the same SSH URL, and run `git merge --ff-only FETCH_HEAD`. The two ancestry checks succeed when both checkouts contain the required changes.

```sh
git clone --branch design/strands-agent-migration \
  "${MARIE_DEV_HOST}:/home/greg/dev/marieai/marie-ai" marie-ai
git clone --branch main "${MARIE_DEV_HOST}:/home/greg/dev/marieai/marie-studio" marie-studio
git -C marie-ai merge-base --is-ancestor e5568de6 HEAD
git -C marie-studio merge-base --is-ancestor 50100e45 HEAD
```

1. From `marie-ai`, run `./dev.sh --check`, then `./dev.sh`. Use the Studio URL it reports and select a fabric with a model-backed worker. [Register a development agent worker](#register-a-development-agent-worker)
2. Build the blueprint from the tracked JSON and YAML on this machine. Import it, publish both plans to the fabric, and run `delivery-summary` once and `parallel-delivery-review` twice. [Import and run in Studio](#import-and-run-in-studio)
3. Open **Jobs → Data → Output** for each agent job. The parallel runs should have different job IDs, two saved findings per run, and a completed join. Check that the findings report one missing carton and a one-day delay. Import the prefab, drag it onto a new plan, publish it, and run it to see the carrier question. [Reuse the prefab](#reuse-the-agent-as-a-prefab)

To repeat the PostgreSQL check independently, set `MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT` to the loopback port of a disposable PostgreSQL 17 server with pgvector. Run the following test from `marie-ai`. The fixture connects as `postgres` and creates its own database.

```sh
.venv/bin/python -m pytest -q --confcutdir=tests/integration \
  tests/integration/agent/test_delivery_review_examples.py::test_second_submission_preserves_both_runs_and_their_answers
```
