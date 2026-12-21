# Marie workflow examples

## Review a PDF with the sandbox agent

The PDF invoice example uses the existing `agent_executor://agent/execute` endpoint with `workload: invoice`. Submit a document revision and PDF digest, review the proposed note in Studio, and resume the same job. An approved tool call writes the note once, including across retries. [Run the PDF invoice example](../../deploy/firecracker/durable-suspension.md)

## Review invoice fields submitted through a form

The invoice example uses a registered one-node scheduler plan to prepare a note, an assigned HITL approval for the exact proposal and document revision, and a second, approval-bound plan to publish a receipt. A pending review occupies no worker. A rejection creates no publication job.

Build the wheel with `uv build --wheel packages/marie-workflow-examples`. Install it in the existing Marie server environment. The invoice worker serves both `/invoice/propose` and `/invoice/publish`.

The deployment guide includes executor registration, event grants and subscriptions, an example submission, result inspection and test commands. [Run the invoice workflow](../../deploy/firecracker/invoice-workflow.md)

## Run the external reviewer

After registering the invoice workflow, run the example on the reviewer's own machine. It needs Python 3.12, the Marie event gateway, and the Studio API that serves signed HITL waitpoints. The reviewer application talks to both over HTTP. [Register the invoice workflow](../../deploy/firecracker/invoice-workflow.md#register-the-workflow-for-the-organization)

1. In the organization, assign the `invoice-review` destination to the person running the app. Give the application's event key `events:read` and `events:publish` with the exact registered `invoice-submitted` source. Read access covers this organization's event history, so keep the key with the local reviewer process.
2. Set `GATEWAY` and `STUDIO_API` to the service origins, `ORG` to the organization UUID, and `RESULTS_RULE_ID` to the UUID of the registered `invoice-results` subscription. The gateway lists its `name` and `id` at `GET /api/events/rules` with the event key. Use HTTPS for remote services. Run the following from the Marie-AI checkout.

```bash
uv run --isolated --no-project --python 3.12 \
  --with './packages/marie-workflow-examples[reviewer]' \
  invoice-reviewer --gateway "$GATEWAY" --studio "$STUDIO_API" \
  --organization "$ORG" --results-rule "$RESULTS_RULE_ID"
```

3. At the terminal prompts, enter the event API key and sign in as the assigned reviewer. Set that person's active Studio organization to `ORG`. For an existing session or SSO, supply its user access token in `MARIE_REVIEWER_ACCESS_TOKEN`. The event key can also be supplied in `MARIE_EVENT_API_KEY`. The process keeps credentials on the local server.
4. Open the private loopback link printed in the terminal (port `8765` by default) and select **New invoice**. Try document `invoice-17`, revision `1`, invoice number `INV-17` and `USD 119.25`. Open the pending request and confirm that the proposed note reads **Invoice INV-17 totals USD 119.25.** Choose **Approve**. In **History**, the decision appears first. The publication ID appears when the publication job finishes and the result subscription receives its CloudEvent.
5. Submit revision `2` and choose **Reject**. History records the rejection. The workflow ends with that decision and creates no publication job. Retrying an identical submission reuses the event ID for that document and revision.

The external app publishes `example.invoice.submitted.v1`, lists the current user's assigned HITL requests, and casts a vote through the request's signed completion URL. Marie emits `ai.marie.review.completed.v1` after the vote commits. The app matches `example.invoice.published.v1` to the review using its CloudEvents causation ID. It includes all assigned open invoice reviews and recent history. Receipt lookup covers the latest 100 deliveries of the results subscription. The example binds to loopback for one signed-in reviewer.
