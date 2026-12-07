# Run the durable invoice review pilot

A trusted tenant operator submits a text-bearing invoice. Marie creates a two-job DAG on the `invoice_tool_review` queue. A dedicated worker invokes `AgentExecutor` and starts a fresh Firecracker guest. When Strands proposes a note, the worker parks the encrypted checkpoint in PostgreSQL and releases the VM. A human can vote the next day. A worker restores the frozen tool call, and the dependent job records the publication receipt or the trusted denial. The guest uses the standalone `marie.agent` wheel, reads the verified PDF from a read-only drive and reaches the host broker over vsock. Deployment and scheduler code live in the server checkout.

Run these commands in Bash from the repository root with the Marie Python 3.12 server environment active. Install the `agent-reviews` extra on the reviewer service. Use a dedicated scheduler database, a versioned S3-compatible bucket and one tenant per worker pool. Each worker node needs x86_64 Linux, KVM, cgroup v2, `setpriv` and `mkfs.ext4`. The builder also needs Docker, `uv`, `curl`, `unzip` and `mksquashfs`. [Guest build and supervisor setup](README.md)

## Build and sign the guest

Choose an empty private build directory. Set `MODEL_NAME` to the model ID and `MODEL_URL` to the exact OpenAI-compatible HTTPS endpoint ending in `/chat/completions`. Local AIMock may use loopback HTTP. The URL contains no credentials or query string.

```bash
export BUILD_DIR="$PWD/build/invoice-guest"
deploy/firecracker/build-image.sh "$BUILD_DIR"
python - <<'PY'
import hashlib, json, os
from pathlib import Path

directory = Path(os.environ['BUILD_DIR'])
profile = dict(model=os.environ['MODEL_NAME'], model_url=os.environ['MODEL_URL'],
               sdk_version='1.69.0')
for name in ('firecracker', 'jailer', 'kernel', 'rootfs'):
    with (directory / name).open('rb') as asset:
        profile[name + '_sha256'] = hashlib.file_digest(asset, 'sha256').hexdigest()
(directory / 'profile.json').write_bytes(json.dumps(profile, sort_keys=True).encode())
PY
```

Have your release signer review the endpoint and asset hashes and **sign the exact bytes of `profile.json` using Ed25519**. The signer returns a detached 64-byte signature. Save its standard base64 encoding as `profile.sig`. Obtain the base64-encoded **raw 32-byte public key** (`MARIE_INVOICE_PROFILE_PUBLIC_KEY`) and the approved lowercase SHA-256 of `profile.json` (`MARIE_INVOICE_PROFILE`) through the trusted release channel. Keep the signing key with the signer. Verify the release before installing it.

```bash
base64 -w0 < "$DETACHED_BINARY_SIGNATURE" > "$BUILD_DIR/profile.sig"
python - <<'PY'
import os
from pathlib import Path
from deploy.firecracker.profile import load_profile

load_profile(Path(os.environ['BUILD_DIR']), os.environ['MARIE_INVOICE_PROFILE'],
             os.environ['MARIE_INVOICE_PROFILE_PUBLIC_KEY'])
PY
```

Install the four assets, `profile.json` and `profile.sig` on each node under `MARIE_INVOICE_PROFILE_DIR`, for example `/opt/marie/invoice-profile`. The supervisor requires root ownership, absolute paths, no symlinks and no group or world write permission on these files and their ancestors. Keep the binaries executable by root and the two profile files readable by the worker and submitter. Keep compatible profiles and checkpoint keys available until admitted jobs drain.

## Provision storage and grants

Use a fresh pilot database and the release's full scheduler schema bundle with PostgreSQL 17, pgvector and pg_trgm available. This release installs schema revision **110**. Use the default `marie_scheduler` schema for a fresh full installation because earlier migrations reference that name explicitly. Point each process's libpq service entry at the dedicated database. Use separate credentials for migration, entitlement synchronization and application services.

```bash
export MARIE_INVOICE_DSN='service=invoice-pilot'
export PGSERVICE=invoice-pilot
export MARIE_INVOICE_SCHEMA=marie_scheduler
export MARIE_SCHEMA_DIR="$PWD/config/psql/schema"

python - <<'PY'
import asyncio, os
from marie.scheduler.repository.async_job_repository import AsyncJobRepository
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

async def install():
    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(os.environ['MARIE_INVOICE_DSN'])
    try:
        await AsyncJobRepository({}, pool=pool).create_tables('marie_scheduler')
    finally:
        await pool.close()

asyncio.run(install())
PY
psql -X -c 'SELECT max(version) FROM marie_scheduler.version'
```

Enable versioning on an existing bucket with server-side encryption support. Admission uploads with SSE-S3 (`AES256`) and records the version ID, size and SHA-256. Scope S3 access to `invoice-inputs/<namespace_id>/<tenant>/`. Obtain the store UUID with `SELECT namespace_id FROM marie_scheduler.invoice_storage_namespace`. The operator needs bucket-versioning lookup and object writes. Workers need reads of exact versions. Give the maintenance identity permission to list and delete eligible versions in its assigned scope. Preserve referenced versions through retention and recovery.

```bash
aws s3api put-bucket-versioning --bucket "$MARIE_INVOICE_BUCKET" \
  --versioning-configuration Status=Enabled
aws s3api get-bucket-versioning --bucket "$MARIE_INVOICE_BUCKET"
```

Synchronize the authoritative tenant, document and reviewer grants into the three grant tables. This transaction illustrates one confirmed active assignment. Supply the exact OIDC issuer and subject. Repeat after fresh authority checks at an interval shorter than `MARIE_REVIEWER_MAX_GRANT_LAG_SECONDS` (default 300). For removed assignments, update the matching row with `enabled=false, synced_at=clock_timestamp()`. An unavailable authority source must let timestamps age.

```bash
psql -X -v ON_ERROR_STOP=1 -v tenant="$MARIE_INVOICE_TENANT" \
  -v doc="$DOCUMENT_ID" -v issuer="$MARIE_REVIEWER_ISSUER" -v reviewer="$REVIEWER_SUBJECT" <<'SQL'
BEGIN;
INSERT INTO marie_scheduler.invoice_tenant_grant (tenant_id) VALUES (:'tenant')
  ON CONFLICT (tenant_id) DO UPDATE SET enabled=true, synced_at=clock_timestamp();
INSERT INTO marie_scheduler.invoice_document_grant (tenant_id,document_id)
  VALUES (:'tenant',:'doc') ON CONFLICT (tenant_id,document_id)
  DO UPDATE SET enabled=true, synced_at=clock_timestamp();
INSERT INTO marie_scheduler.invoice_reviewer_grant (tenant_id,document_id,issuer,subject)
  VALUES (:'tenant',:'doc',:'issuer',:'reviewer') ON CONFLICT (tenant_id,document_id,issuer,subject)
  DO UPDATE SET enabled=true, synced_at=clock_timestamp();
COMMIT;
SQL
```

Set tenant budgets using `invoice_tenant_grant.max_parked`, `max_stored_bytes` and `max_model_tokens`. Role removal closes the human's access. Tenant or document revocation invalidates pending publication authority.

## Start the services

Supply configuration to each process through its service manager. The host services share the pilot database and schema. Configure the same maximum entitlement lag on the worker, supervisor and reviewer.

| Process | Additional configuration |
| --- | --- |
| Root supervisor, one per worker node | `MARIE_INVOICE_NODE`, `MARIE_INVOICE_SUPERVISOR` (absolute socket path), `MARIE_INVOICE_PROFILE_DIR`, `MARIE_INVOICE_PROFILE` and `MARIE_INVOICE_PROFILE_PUBLIC_KEY`. |
| Dedicated unprivileged worker | Same node, socket and profile as its supervisor. Set `MARIE_INVOICE_TENANT`, `MARIE_INVOICE_BUCKET`, S3 workload identity, `MARIE_INVOICE_CHECKPOINT_KEY` (base64 of 32 random bytes, shared by eligible replacement workers) and optionally `MARIE_INVOICE_MODEL_TOKEN`. Use `MARIE_INVOICE_PREVIOUS_CHECKPOINT_KEYS` for comma-separated old base64 keys during rotation. |
| Trusted tenant submitter | Tenant, bucket, S3 write identity and signed profile configuration. Status and cancellation need only the tenant and database configuration. |
| Reviewer API | `MARIE_REVIEWER_ISSUER`, `MARIE_REVIEWER_AUDIENCE` (dedicated audience), `MARIE_REVIEWER_JWKS_URL` (HTTPS) and optionally `MARIE_REVIEWER_MAX_GRANT_LAG_SECONDS`. The verifier accepts RS256 bearer tokens. Publish new verification keys at least five minutes before use to allow JWKS caches to refresh. |

Create a root-only persistent supervisor state directory, for example `/var/lib/marie-invoice`, and a root-owned socket parent traversable by the worker, for example `/run/marie-invoice`. Set `MARIE_INVOICE_SUPERVISOR=/run/marie-invoice/control.sock`. Delegate a cgroup v2 parent and enable its `cpu`, `memory` and `pids` subtree controllers. Reserve distinct non-root UID/GID ranges for jailed slots. Give the worker a unique, stable node ID and service UID. Start each command under its assigned service account.

```bash
# Root supervisor on each node. CGROUP_PARENT is relative to /sys/fs/cgroup.
python -m deploy.firecracker.service --state /var/lib/marie-invoice --capacity 1 \
  --worker-uid "$WORKER_UID" --worker-gid "$WORKER_GID" \
  --base-uid "$FIRST_JAIL_UID" --base-gid "$FIRST_JAIL_GID" --cgroup-parent "$CGROUP_PARENT"

# Dedicated worker on the same node. It polls Marie's DAG store and invokes AgentExecutor.
python -m marie.scheduler.invoice_worker work

# Separate reviewer service behind an HTTPS ingress.
python -m uvicorn marie.api.invoice_review_service:create_app --factory --host 127.0.0.1 --port 8080
```

## Submit, review and inspect

Use a local PDF the tenant operator is authorized to read. The guest accepts up to 8 MiB, 16 text-bearing pages and 64 KiB of extracted text. The CLI admits a 72-hour workflow, with up to 48 hours for a pending decision and five minutes per active segment.

```bash
submission=$(python -m marie.scheduler.invoice_worker submit "$DOCUMENT_ID" "$INVOICE_PDF")
job_id=$(jq -r .job_id <<<"$submission")
python -m marie.scheduler.invoice_worker status "$job_id"
```

When status reports `waiting_review`, copy its `review_id` to the human. From a terminal with access to the HTTPS reviewer service, the following command prompts for the personal OIDC token, displays the escaped note, destination, input version, expiry and digest, then asks for `approve` or `deny`. After a connection failure, reuse the printed key with `--idempotency-key`.

```bash
python -m examples.agents.review_invoice "$REVIEWER_HTTPS_URL" "$REVIEW_ID"
```

The worker resumes from `resume_ready`. Inspect completion using `status "$job_id"` as above. The dependent's `child_state` becomes `completed` and the disposition is `published`, `denied` or `no_tool`. An authorized reviewer can read the review again to see the committed receipt. To cancel an open workflow, run `python -m marie.scheduler.invoice_worker cancel "$job_id"`. For a business rerun, submit a new job and obtain a fresh decision.

## Qualify the deployment

On an x86_64 host where the test user can open `/dev/kvm`, supply a disposable PostgreSQL database with the test fixture's loopback port, `postgres` database and test-only passwordless `postgres` role. The tests use Docker to start versioned MinIO and Node.js to start AIMock.

```bash
npm ci --prefix Dockerfiles/aimock/programmatic
export MARIE_FIRECRACKER_ASSETS="$BUILD_DIR"
export MARIE_INVOICE_TEST_PORT="$DISPOSABLE_PG_PORT"
python -m pytest -q tests/integration/agent/firecracker/test_kvm.py \
  tests/integration/agent/test_invoice_dag_kvm.py \
  tests/integration/scheduler/test_invoice_review_api.py \
  tests/integration/scheduler/test_invoice_review_repository.py
```

The DAG tests report separate `direct` and `jailed` cases. Pytest skips the jailed cases until you supply a worker kernel. To exercise the production jailer locally, enable nested KVM on an x86_64 host and set the following environment variable in addition to the two above. Point it at a readable copy of the bootable kernel for the running host release. Install that release’s KVM modules, QEMU, static BusyBox, `file`, kmod and e2fsprogs. Install `zstd` or `xz` if the host ships its KVM modules in that format. The kernel must have virtio PCI, virtio block, virtio console, devtmpfs, ext4 and SquashFS built in. Allow 2 GiB of RAM per concurrent test worker.

```bash
export MARIE_TEST_WORKER_KERNEL="/path/to/vmlinuz-$(uname -r)"
python -m pytest -q tests/integration/agent/test_invoice_dag_kvm.py
```

The fixture builds a fresh worker disk from the current checkout and the checksummed guest assets. For each agent attempt, it boots a disposable Linux worker with nested KVM and no network interface. Root inside that worker invokes the production jailer. The fixture checks the live VMM’s chroot, mount namespace, UID/GID, effective capabilities, no-new-privileges flag, seccomp mode and cgroup limits. Before acknowledging teardown it checks the on-disk cleanup record and the removal of the jail and cgroup. PostgreSQL, versioned MinIO, AIMock, the reviewer API and the supervisor control socket run outside the disposable worker. Both launcher modes exercise approval with a lost publication acknowledgement, denial, and downstream consumption. The nested test uses one slot per disposable worker. It uses a test signing key for reviewer tokens and checks cleanup during that worker’s lifetime. Pytest retains each worker console in its per-case temporary directory.

### Two-host staging run

On two distinct physical workers, install the signed profile and start the configured supervisor service on each. Use the organization’s OIDC issuer, reviewer audience and grant sync. Run `work --once` on A to park a proposal. Verify the origin attempt’s teardown acknowledgement, empty jail cgroup and released capacity. Leave the job parked overnight while entitlement sync continues. Restart the reviewer and worker services, submit the human decision through the HTTPS API, and run `work --once` twice on B for the continuation and dependent. Repeat for denial. Record the physical host identities, elapsed time between the origin cleanup and decision, and final DAG state. Expect one downstream consumption per job, one receipt for approval and zero for denial.

Before production, exercise node loss, quarantine and recovery on the target hosts, concurrent decisions and cancellation, OIDC key changes, encrypted storage retention and operator rollback. Set numerical targets before measuring boot, resume, teardown, backlog and cost. Drain by stopping admission while compatible workers, supervisors, reviewer service and grant sync continue. During a drained maintenance window, run `python -m marie.scheduler.invoice_worker gc-inputs` against the authoritative database and bucket. The sweep excludes concurrent submissions for that tenant and deletes unreferenced versions older than one day. [Durable contract](../../docs/superpowers/specs/2026-12-03-durable-invoice-tool-review.md) · [Qualification record](../../docs/superpowers/reviews/2026-12-03-firecracker-invoice-implementation.md)
