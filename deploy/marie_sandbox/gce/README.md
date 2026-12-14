# Compute Engine test guest

The [application](canary.yml) and [plugin](plugin-canary.yml) use the same named release. Keep admission closed during qualification. Workers use Google Auth with the requests transport and a least-privilege test identity for launch and recovery. Use a fresh release name every time and retain the old profiles until cleanup finishes.

## Bake a native guest

1. Prepare an approved raw ARM64 Ubuntu 24.04 boot disk with systemd, Python 3.12, the unprivileged ubuntu user and network initialization. Exclude reusable credentials, user login, project startup scripts and other untrusted bootstrap participants. Verify the base disk against the trusted release digest.
2. Build the [scheduled OCI target](../aws-canary.md) for ARM64. Record its local content ID, registry digest, bytes and inventory. Use the application-only image for the first qualification.
3. Use an offline build host with Docker, libguestfs and a trusted GPG signing identity. The script copies the base, installs the release and service in the copy, and signs the base, source and disk digest record.

```bash
deploy/marie_sandbox/gce/build-guest.sh "$BASE_RAW" "$BASE_SHA256" \
  marie-sandbox:arm64 "$NEW_DISK_RAW" "$SIGNING_FINGERPRINT"
```

Verify the signature and disk hash before authorized import. Fill in the project, zone, subnet, machine type, image name and numeric ID in a copy of [the profile](example.json). Generate the deployment files from the same local image used to build the disk. Use the immutable image ID recorded in the signed build output if a tag could have changed.

```bash
.venv/bin/python -m deploy.marie_sandbox.release build/gce-canary.json \
  --gce build/compute.json --image "$(sed -n 's/^image=//p' "$NEW_DISK_RAW.release")"
```

Install `build/gce-canary.json` as `/etc/marie/sandbox/releases/gce-canary.json` on each worker. Install `build/gce-canary.gce.json` as `/etc/marie/sandbox/gce/gce-canary.json` on the same workers. Neither command provisions a VM.

For a second plugin-enabled release, build the mixed OCI target with the signed package catalog. Pair the plugin fragment with the [worker declarations](../README.md#cloud-extraction-workers). Supply `MARIE_SANDBOX_PLUGIN_VERIFY_KEY` as the base64 public verification key at build time. Repeat the guest tests with both policies in separate VMs.

## Qualify the private route

Use a dedicated project with no default VM identity. Forbid external addresses. Allow TCP 9443 only from trusted workers on the private subnet. Apply an external deny-by-default egress policy to the recorded network tag. Keep direct model and document access disabled. Grant management API permissions only to the workers. Ensure no other principal can replace an instance under the same name between inspection and deletion.

Each insert uses a new disk, an attempt-specific request ID and a [DELETE lifetime backstop](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime). The controller sends its ephemeral public certificate, expiry and binding in metadata. The guest publishes a single public certificate using [guest attributes](https://docs.cloud.google.com/compute/docs/metadata/manage-guest-attributes). Only the verified boot code may execute during pinning. The controller checks ownership and numeric identity around the attribute read and rejects pin changes. The guest accepts one mutually authenticated TLS connection. Readiness covers the attempt, organization, binding, worker certificate, expiry and numeric instance ID. Input and result bytes travel over this channel. No cloud storage credentials enter the guest.

Keep project, zone and release out of task fields. Configure a timeout that covers measured startup and execution. Require native ARM64 Box denial, a bounded Python result, absence of metadata credentials, plugin policy tests, fresh VM IDs on retry, observed p50/p95 timings, cost, and confirmed disk and VM absence after settled operations. Offline API simulations and loopback TLS tests cover only local behavior.

On rollback, close admission. Keep recovery permissions and immutable profiles until all outstanding operations and numeric identities have been reconciled. Investigate missing operation records, ownership conflicts and disks left behind before releasing capacity.

## Reconcile an unresolved allocation

Keep the execution resource pending until recovery confirms settlement and absence of both resources. Pause new work on the affected route if failures accumulate. Keep a replica with the matching release and cleanup permissions running.

1. Read the allocation's recorded project, zone, instance name, ownership labels, numeric instance and disk IDs, and insert and delete request IDs. Match these against the zonal operations and the provider audit trail. Record operation names and timestamps with the incident.
2. For an unknown insert, look up the exact client operation ID. Allow recovery to observe its terminal result. Never replay an insert. If no operation is visible, fence the original launcher and escalate to the platform owner for proof of settlement. An empty inventory or elapsed lifetime alone cannot establish settlement. Leave the allocation pending when proof is unavailable.
3. For a delete, recovery follows the recorded operation. It can resume an interrupted request with the same ID. Only a terminal operation reporting exclusively `INTERNAL_ERROR` for the pinned instance permits a new request ID. The next pass checks ownership, both numeric IDs, the image and the single auto-delete boot disk again. Recovery allows two additional generations and preserves each request and operation in the allocation record.
4. Escalate permanent errors, exhausted retries, partial inventory and identity mismatches. Resolve permission failures or orphaned resources through the infrastructure owner. Preserve conflicting resources for investigation. Never clear a cleanup flag or reassign a name to force capacity free.
5. Verify the insert has settled, both resources are absent and recovery has recorded `cleanup='confirmed'` before closing the incident. The scheduler tracks worker availability in etcd independently.
