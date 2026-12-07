---
sidebar_position: 6
---

# Agent Patterns

The examples build each pattern with `strands.Agent`. Choose the tools, prompt, and model for the task.

| Pattern | How it works | Example |
|---------|--------------|---------|
| Assistant | The model calls arithmetic, time, or file tools and uses their results to answer. | `agent_simple.py`, `agent_assistant.py` |
| Planner | The system prompt asks the model to outline steps, execute them with tools, and verify the result. | `planning_agent.py` |
| Vision assistant | A vision-capable model receives image bytes along with the user request. Image tools can crop, resize, or convert local files. | `assistant_vision.py` |
| Document processor | Document tools call the Marie API for OCR, classification, and extraction. | `document_agent.py`, `vision_document_agent.py` |
| Specialist router | A coordinating Strands agent receives other Strands agents as tools and delegates tasks to them. | `multi_agent_router.py` |
| Document review | Concurrent specialists return typed findings. A debate and judge produce a structured approval or escalation decision. | `document_review_workflow.py` |

## Specialist routing

In the router example each specialist gets its own name, description, and tool list. For an arithmetic request the router calls `math_assistant`, which calls `calculator`. Strands returns the specialist's answer to the router. The router can answer general questions itself.

```bash
python examples/agents/multi_agent_router.py --task "Calculate 25 * 4" --debug
```

## Document processing

Use a model that accepts images for visual questions. Set `MARIE_API_URL` and the service credentials when using the Marie API tools. To inspect how the decision workflow handles a risky invoice with deterministic specialists, run the sample from the repository root.

```bash
python examples/agents/document_review_workflow.py --sample risky
```

Use `--mode live --model MODEL_ID` to run the review with Strands-backed specialists. See the commands and tool lists in the [examples guide](./examples.md).
