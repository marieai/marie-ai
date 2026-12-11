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
