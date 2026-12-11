---
title: Run a reviewed invoice agent in Firecracker
description: Configure the signed invoice worker and follow a proposed note across guest teardown, review and publication.
---

The invoice worker runs a native Strands agent on a PDF admitted to `agent_executor://agent/execute`. When the agent proposes a note, the worker persists its checkpoint and tears down the guest. Approval starts the continuation in a fresh VM. The existing job and agent session connect the two attempts.

## Provision the invoice worker

1. Prepare an x86_64 Linux execution host with KVM and a cgroup-v2 subtree for the Firecracker supervisor. Give the worker access to its protected Unix socket. The node supervisor starts and reaps one jailed microVM per active attempt. The query-plan node selects the executor endpoint. [Supervisor host configuration](https://github.com/marieai/marie-ai/blob/b5dd39d2cc936eaf101d1dcd670bb4fb1b630785/deploy/firecracker/README.md#operate-the-supervisor)
2. Install `marie-agent` and `marie-workflow-examples` in the worker environment. From the matching Marie AI checkout, build the invoice image into an empty directory. Use the new asset hashes when signing the profile.
3. After scheduler bootstrap, install the example's note table in the scheduler database. The commands below use the deployment's configured libpq service. A separate worker database role needs schema usage and read/insert permissions on this table.

```bash
deploy/firecracker/build-image.sh /tmp/marie-invoice-assets --invoice-example
PGSERVICE=marie_scheduler psql -X -v ON_ERROR_STOP=1 \
  -f packages/marie-workflow-examples/src/marie_workflow_examples/invoice/notes.sql
```

Set `"capability": "invoice"` in the signed `profile.json` along with the fixed model endpoint, SDK version, kernel, rootfs, Firecracker and jailer digests. Install the signed assets on the supervisor. In the executor registration, set the matching profile, supervisor socket, input root and credential bindings. The checkpoint encryption key is shared by authorized continuation workers. Keep the key, profile and matching worker/guest versions available while a session is waiting. [Profile signing and supervisor startup](https://github.com/marieai/marie-ai/blob/b5dd39d2cc936eaf101d1dcd670bb4fb1b630785/deploy/firecracker/README.md) · [Complete executor YAML and credential bindings](https://github.com/marieai/marie-ai/blob/b5dd39d2cc936eaf101d1dcd670bb4fb1b630785/deploy/firecracker/durable-suspension.md#configure-the-worker)

## Submit an invoice and review its proposed note

Use an authenticated organization with a configured `human_review` target, such as `invoice-review`, and an operator-managed `resume` target for the same queue and fabric. Route the organization's `ai.marie.job.suspended.v1` events to the review target. Route `ai.marie.review.completed.v1` events with that review binding to the resume target. Include both approval and rejection, since either decision completes the pending call. [Review and continuation rule configuration](https://github.com/marieai/marie-ai/blob/b5dd39d2cc936eaf101d1dcd670bb4fb1b630785/deploy/firecracker/durable-suspension.md#register-cloudevent-review-and-continuation-rules)

Place a test PDF called `invoice-17.pdf` under the configured `input_root`. From that directory run `sha256sum invoice-17.pdf`. Use its 64-character digest in the following parameters on a query-plan executor node targeting `agent_executor://agent/execute`.

```json
{
  "task": "Read the invoice and propose its summary using publish_invoice_note.",
  "document_id": "invoice-17",
  "document_revision": 1,
  "input_path": "invoice-17.pdf",
  "input_sha256": "<digest from sha256sum>"
}
```

The first guest reads the verified invoice input and proposes a note. The host validates the pending call and stores the encrypted Strands checkpoint. In Studio, the assigned reviewer opens the **HITL Inbox**, selects the request and submits **Approve** or **Reject**. The next guest restores the interrupted call from the authenticated checkpoint. It does not reopen the original PDF.

| Across guest teardown | What survives |
| --- | --- |
| Job and agent state | PostgreSQL retains the DAG, job, session, wait ID, encrypted checkpoint, interrupt and cleanup record. The next activation gets a new attempt ID. |
| Execution resources | The previous guest and its temporary work area are released. The supervisor keeps persistent node inventory to reconcile cleanup after a restart. |
| Decision and business effect | Approval permits one note for this job, session and Strands tool-use ID. An identical publication retry receives its saved receipt. Rejection resumes with a denied tool result and writes no note for that call. |

## Check the result

In psql set `job_id` to the agent job UUID. After approval this query returns one row per approved call, even if a worker lost the publication receipt and retried it. After rejection alone it returns zero rows. Purging the job through DAG deletion also removes its published notes.

```sql
SELECT id AS effect_id, session_id, tool_use_id, run_attempt_id, published_at
FROM marie_workflow_examples.invoice_note
WHERE job_id = :'job_id'::uuid
ORDER BY published_at;
```

If the reviewer has acted but no new guest starts, check whether the supervisor has confirmed teardown for the suspended attempt and whether the wait has expired. [Inspect a checkpointed wait](../getting-started/job-management/checkpointed-waits.md#inspect-an-overdue-wait)

The native qualification uses a built invoice image, a disposable PostgreSQL server with `vector`, a matching Studio checkout with dependencies installed, and KVM. It exercises approval, rejection and a lost publication receipt against a fixture model. [Native test and qualification commands](https://github.com/marieai/marie-ai/blob/b5dd39d2cc936eaf101d1dcd670bb4fb1b630785/deploy/firecracker/durable-suspension.md#run-qualification)
