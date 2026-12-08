# Marie workflow examples

The invoice example uses a registered one-node scheduler plan to prepare a note, a Studio approval request to bind the exact proposal to its document revision, and an approval-bound agent action to publish a receipt. A pending review occupies no worker. A rejection creates no publication job.

Build the wheel with `uv build --wheel packages/marie-workflow-examples`. Install it in the existing Marie server environment. Build the agent action with the shared `marie-plugin-runtime` package using `python -m marie_workflow_examples.invoice.build_plugin invoice-note-v1.zip`. The archive contains a deterministic action and the standard plugin transport.

The deployment guide includes executor registration, event grants and subscriptions, an example submission, result inspection and test commands. [Run the invoice workflow](../../deploy/firecracker/invoice-workflow.md)
