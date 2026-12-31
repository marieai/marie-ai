# Run the M3Forge Environments VM pilot

Use a disposable Ubuntu VM to exercise Kubernetes across a private network
boundary. This local pilot prepares one K3s node for a Blank Workspace.
It leaves the existing Vagrant and k3d installations alone. The VM shares
the workstation's physical resources. A separate host test is still needed.

## Prepare the host

Use an x86-64 Ubuntu host with KVM, Snap, Bash, jq, uuidgen, kubectl and Go.
The guest needs HTTPS access to Ubuntu, GitHub releases, GHCR, Helm, the
External Secrets chart repository and the K3s image registries.

Run `sudo snap install multipass` once. Check `multipass version` and
`multipass list` as the normal operator. Run the scripts as that user.
The pilot defaults to Ubuntu 24.04, 12 vCPUs, 24G RAM and a 100G virtual
disk. The disk also holds the OS, images, logs and Kubernetes state. The
Minimal profile requests 6 GiB across eight claims when active.

Set VM_NAME, VM_CPUS, VM_MEMORY and VM_DISK in the shell to override the
defaults. See `.env.example`. Scripts never source an environment file.
Use a fresh name in the form `m3forge-k8s-NN` for each VM.

## Prepare and inspect the guest

Run from this directory with the two repositories checked out side by side.
Adjust STUDIO if the checkout is elsewhere. For a fresh VM, `./create.sh`
alone brings up K3s. Use the script to render the cloud-init template before
launch. The raw template contains placeholders.

```bash
STUDIO="$(realpath ../../../marie-studio)"
mkdir -p "$HOME/.local/bin"
export M3CTL="$HOME/.local/bin/m3ctl-pilot"
(cd "$STUDIO/packages/m3ctl" && GOWORK=off go build -o "$M3CTL" ./cmd/m3ctl)
./create.sh
./controllers.sh
./inspect.sh
```

Stop at the first error. Review the result of each step.

1. `create.sh` refuses existing names and renders `cloud-init.yaml` with a
   fresh ownership marker and the contents of `install-k3s.sh`. Cloud-init
   runs that installer on first boot. It installs K3s v1.35.12+k3s1 with
   containerd, disables Traefik and ServiceLB, enables encryption of Kubernetes
   Secrets and saves the initial kube-system UID in the guest.
2. After cloud-init finishes, `create.sh` runs `bootstrap.sh` automatically.
   It checks the guest record against the live UID, records it on the host
   and runs `verify.sh` for API, node, storage class, disk and inode checks.
   To resume an owned VM created with the earlier marker-only template,
   run `./bootstrap.sh` once. It uses the same installer and refuses to adopt
   an unrecorded K3s service. Run `multipass shell m3forge-k8s-01` for a
   guest shell. No separate SSH configuration is needed.
3. `controllers.sh` reserves fresh workload, control and history namespaces
   and records their UIDs. It installs Flux Operator 0.65.0 with Flux 2.10.2
   and External Secrets Operator 1.2.1 scoped to the workload namespace.
   The script checks SHA-256 pins for the Helm 4.2.3 binary archive and both
   charts. Helm bootstraps the controllers only. Flux owns workspace releases.
4. `inspect.sh` builds a private, temporary kubeconfig using the guest CA,
   the VM's internal IPv4 address and a ten-minute inspection token. The
   cluster administrator kubeconfig stays inside the guest. The standalone
   CLI cross-checks the recorded UID over the host-to-VM API endpoint and
   reads the named objects. Treat the JSON report as private.

State lives in `${XDG_STATE_HOME:-$HOME/.local/state}/m3forge/multipass/$VM_NAME`.
Use the current run's successful exit and the report timestamp. An earlier
report can remain on disk after a failed check. For remote qualification,
compare the VM, cluster and namespace identifiers with independent records.

## Test credential delivery before deployment

Run this optional test after the first successful inspection, while the
workload namespace is still empty. Use a trusted development host with
`ip`, OpenSSL, curl, flock, timeout and tar. Use a private Multipass bridge
with trusted guests only. The test listener accepts HTTPS on the bridge
address at port 18200. Leave port 18201 free on loopback.

```bash
M3CTL="$HOME/.local/bin/m3ctl-pilot" ./probe-credentials.sh
```

The script verifies the VM, cluster and workload namespace identities.
It refuses to start if it finds Pods, Secrets, SecretStores or ExternalSecrets
in the namespace. It downloads a checksum-pinned OpenBao 2.7.4 archive and
caches it in the VM's private operator directory. The server runs as the
local user on the management host. A temporary TLS certificate binds it
to the private bridge address. No changes to the host trust store are needed.

The probe uses synthetic data and a unique test organization. It exercises
the standalone credential writer, restarts a single-node Raft provider,
checks version and path isolation, then creates a namespaced SecretStore
and nine ExternalSecrets. The script compares the projected database value
inside the guest by digest. It removes objects by UID, checks for leftover
test resources and retires the provider with its temporary data.

Add `--restore-snapshot` to exercise backup recovery. The test saves a cold
copy of the initialized Raft directory before creating any workspace
credentials. It snapshots the populated provider, stops it and starts the
empty copy with the same seal keys and access policies. It requires nine
missing records before restoring the snapshot. It checks a digest of all
records and their version metadata before reopening the writer journal
and checking ESO. The original test directory, backup and recovery copy
are temporary. This test accepts no external snapshot or provider address.

The single unseal share and ten-minute test tokens are for this disposable
run only. A hosted provider needs independent recovery custody. The probe
uses the administrator's console to install test references. A real
workspace receives its approved references through Flux.

If the provider fails, check port availability and the bridge route. If
the SecretStore times out, check the guest's connectivity to the bridge
and the ESO controller's readiness. Each provider process has a ten-minute
limit. Concurrent runs and stale probe records block a new run. If cleanup
cannot confirm removal, the operator directory retains a `probe-*.receipts`
file with object paths and UIDs. A pending entry records a creation attempt.
Check the original namespace UID and the live object UIDs before cleanup.
Preserve any replacement object. Retire leftover records only after
verifying the test resources and provider are gone.

## Test private Git and OCI delivery

Run `./probe-delivery.sh` on the host after inspection. Use an empty control
namespace and a private Multipass bridge with trusted guests only. The
host needs Git, Docker, Helm, curl, OpenSSL, tar, iproute2 and flock. The
script uses port 18301 on the bridge. It starts a disposable Gitea 1.25.3
container on the development host and caches a checksum-pinned Linux
amd64 crane archive in the private tools directory. The VM uses K3s and
containerd. The existing Studio Gitea service receives no test writes.

The probe creates a private Git repository and separate Git and package
tokens. It pushes a marker commit, an OCI Helm chart and a data-only
container image. Flux must fetch the exact Git commit and chart digest.
K3s must pull the image with read-only credentials. The guest helper
temporarily installs the registry certificate for that endpoint only.
It removes the test image and certificate on exit. No application runs.

The normal cleanup path stops the test container and removes the two Flux
sources and their credentials by UID. If interrupted, inspect the matching
`m3-gitea-probe-*` container, private receipt file, control namespace and
guest registry directory before retrying. Preserve any existing objects
that do not match the test. If either Flux source fails, check the bridge
route, TLS trust and the reader's access to the private repository or
package. A working Git clone alone does not verify registry access.

Run `./probe-delivery.sh --blank-chart` to repeat this check with the
composed Blank Workspace chart. It uses the local Helm charts and the
matching Studio checkout. Override the latter with an absolute `STUDIO`
path. A read-only token retrieves the archive by its OCI manifest digest.
The script checks its SHA-256 and bytes against the local package and runs
the hosted render and candidate tests on that retrieved archive. Flux
must report the same manifest digest. This check installs no HelmRelease.
The node still pulls a disposable data-only image.

Run `./probe-delivery.sh --blank-release` to verify the runtime images and
Pod admission. Install Mike Farah's `yq` v4 on the host. Use an empty
workload namespace with the current Restricted Pod Security policy.
Prepare the Linux amd64 builds in the Studio checkout's
`packages/m3ctl/scripts/flux-dev/blank-images.txt` on the host. Allow space
for the disposable registry plus one Docker image archive at a time.
Use a clean guest without cached copies of the release builds. CRI removal
can affect aliases of the same image. The probe checks the guest's image
IDs before pulling anything.

Before uploading, the probe checks that every migration directory in
the Forge image contains a nonempty `migration.sql`. If this fails,
rebuild the `prod` target from the Studio `docker/Dockerfile.allinone`
and run `bash docker/verify-prod-image.sh marie-flux-dev/forge:dev`.
An empty leftover directory in a local build context can cause a
bootstrap `ENOENT`. Restore any missing migration files from the matching
release source. Never skip a migration when computing the fingerprint.

The probe uploads all 13 local images to the temporary Gitea registry.
A separate reader compares each pinned manifest's configuration digest to
the local image ID. The candidate builder checks the downloaded chart and
renders all four phases with 14 pinned references. The gateway and mock
executor share a build. K3s must reject anonymous access to each image
and pull all 13 by digest using the package reader.
The temporary registry disappears on exit. Publish and approve a separate
release in a durable registry before installation.

For each phase the probe checks the candidate values digest and obtains
the YAML from `m3ctl environment render --manifests`. It creates the two
chart service accounts temporarily and submits each Pod template with
`kubectl create --dry-run=server`. This includes init containers, sidecars,
hook Jobs and scaled-down workloads. StatefulSet volume references use
ordinal zero. A Pod that allows privilege escalation must be rejected.
Review the template counts when changing the charts. Expected counts are
14 for infrastructure, 15 for migrating and 12 each for active and suspended.
Dry runs leave no Pods and provide no evidence of container startup.

## Test the Minimal storage limits

Run `./probe-storage.sh` after inspection with an empty workload namespace.
Use the same Studio checkout, Helm and Go. The guest needs `xfsprogs`,
loop devices, Pod user namespaces, access to the pinned Python image and
more than 16 GiB free under `/var/lib/rancher` for this test.

The script reads the eight claim names and byte counts from the active
Blank Workspace render. It creates a temporary storage class, prebound
local volumes and a namespace quota. A validation policy scoped to that
namespace rejects extra claims, a different class and size substitutions.
The default storage class stays unchanged.

The guest preallocates one 7 GiB file for 6 GiB of XFS project quotas
plus filesystem overhead. A restricted Pod fills each claim to its limit,
checks that one more block fails and saves a marker. The script removes
the Pod, remounts the filesystem and repeats the test with a new Pod.
All markers and volume and claim UIDs must survive.

Use `./probe-storage.sh --restart-vm` only on the dedicated test VM.
This option stops and starts the guest between the two Pods. It checks
the single node, eight test PVs and absence of other workloads outside
the system, Flux and ESO namespaces. The guest needs systemd, with
`/etc/systemd/system` and `/var/lib/rancher` on the same filesystem.
The script links a temporary mount unit and a K3s drop-in that requires
the XFS mount and checks project quotas before K3s starts. It compares
the boot IDs, node UID, mount timing and claim data after startup.
Cleanup verifies file identity before unlinking the temporary units.

Wait for controller recovery before the next delivery test. Flux can
still be acquiring its leader lease when the node first reports Ready.

```bash
multipass exec m3forge-k8s-01 -- sudo k3s kubectl wait \
  --for=condition=Available deployment -A --all --timeout=180s
```

If K3s fails to start, keep the backing file, boot configuration and
receipts. Use `multipass shell m3forge-k8s-01` and inspect
`sudo journalctl -b -u k3s` and `sudo systemctl status k3s`. For the
recorded probe ID, check the ownership record in
`/var/lib/rancher/m3-<probe-id>`, the matching drop-in under
`/etc/systemd/system/k3s.service.d` and the mount with
`findmnt -M /var/lib/rancher/m3-<probe-id>/xfs -t xfs -O prjquota`.
Restore the original quota mount before starting K3s. Never bypass the
startup check or format the existing backing file to recover the node.

On interruption, compare the private `probe-*.receipts` with live objects.
Check the matching `/var/lib/rancher/m3-probe-*` owner record, mounts and
loop devices. Keep the backing file until the matching volumes are gone
and the device has detached. The mount lasts only for this test. A durable
installation needs its own startup, recovery and reclamation procedure.

## Test managed credential publication

Run `./probe-managed.sh` after the two individual probes. Use the same host
tools, bridge ports and empty namespaces. The script expects the matching
Studio checkout alongside this repository. Set `STUDIO` to its absolute
path for another layout. Docker must have access to `postgres:17-alpine`.

The script builds a fresh standalone CLI. It prepares temporary OpenBao
and Gitea instances, a read-only observer and a Flux service account that
can manage ExternalSecrets in the workload namespace. It uses a private
test directory for credentials and separate Git and OpenBao CAs. The
slot writer pins the public Git CA by SHA-256. Flux receives its own
copy through the reader Secret. The observer cannot
read Kubernetes Secrets or create Pods.

The integration test registers the actual cluster, namespace and controller
UIDs in a temporary PostgreSQL database. It checks that admission refuses
an unenforced storage sample and leaves zero operations. It runs
`environment check-git` on the unused slot and then exercises the worker
with synthetic capacity and release data in that database. The test waits
for Flux to apply the published revision and for ESO to synchronize all
nine references. It stops before infrastructure approval. There is no
management listener and the test identity receives no Helm privileges.

On completion, verify the cleanup message. After an interruption, check
the recorded UIDs in the private `probe-*.receipts` file, the corresponding
control and workload resources and both namespaced and cluster RBAC.
A pending creation without a UID requires inspection. Never delete a
replacement object by name. Check that no credentials remain in the
workload or history namespace and that both temporary providers stopped
before archiving the recovery record and retrying.

## Rehearse the combined deployment

Start with `./probe-delivery.sh --blank-preflight` on the dedicated
single-node guest. Use the same prerequisites as the release, storage
and credential tests. Allow space for all runtime images, the 7 GiB
backing file and Kubernetes overhead. The control, history and workload
namespaces must have their original UIDs and be free of installations.

This command prepares quota-backed PVs, temporary RBAC, an ingress
policy restricted to the workload namespace and a fresh OpenBao
provider. The operator publishes only the versioned ExternalSecret
references to the private test repository. Flux must apply the exact
Git revision and ESO must report all nine references Ready. The operator
then submits each HelmRelease for server dry run as the Flux plan
account, checks the values hash after admission and dry-runs the
gateway enrollment Job. This mode never publishes a HelmRelease.

### Run the disposable installation

Use `./probe-delivery.sh --blank-workspace` only for an approved
disposable rehearsal. It repeats the preflight with new test resources.
The temporary registry, Git repository, provider and files belong to
this run. The guest pulls its images before installation. This requires
the single node to retain the images throughout the test.

1. Publish infrastructure and wait for Flux and the seven initial claims.
2. Initialize Gitea and HyperDX over private port forwards. Deliver the
   additional HyperDX reference. Publish the migration phase and run the
   shared gateway enrollment Job after both database receipts exist.
3. Publish the active phase. Check authenticated Studio setup, Main and
   mock execution.
4. Save a database marker. Suspend and resume the release. Compare all
   eight volume identities, the marker and the authenticated login receipt.
5. Retire the Flux plan, release, projections and claims. Verify that the
   test resources, backing file, registry trust and images are gone.

Each successful phase prints the Git revision, chart digest, Helm revision,
values hash and bound claim count. Match the project numbers printed after
infrastructure to the XFS reports for block and inode usage. The reports
sample each transition and the first mock execution. Measure sustained
growth and peak usage separately before sizing a long-lived deployment.

Allow up to 12 minutes for each publication. The provider and scoped
reader expire after two hours in installation mode. Setup credentials
for individual port-forward sessions expire after ten minutes.
If retirement fails, preserve the private probe directory and UID
receipts. Its `providers` file identifies the guest, temporary provider
process and test Gitea container. Check ownership and Helm status before
cleanup. Keep backing storage and controller permissions until removal
of the release and claims is confirmed. Never reuse an unresolved slot.

## Before admitting hosted workspaces

This pilot leaves admission closed. The local-path provisioner gives no
physical per-volume enforcement. A successful inspection establishes
neither storage isolation nor the availability of a durable OpenBao
installation. Verify backing capacity, DNS, TLS, private Git and registry
access, approved release digests, secret projection and cleanup authority
before the Flux rehearsal. The k3d-only registration and worker commands
cannot be pointed at this VM.

## Lifecycle and troubleshooting

- Use `./status.sh`, `./stop.sh` and `./start.sh`. Start checks the VM marker
  and waits for a registered cluster's API before comparing its UID. Run
  `./verify.sh` and allow controllers to recover before `./inspect.sh`.
  Stop and delete require the registered API to be reachable. When an
  identity check fails, leave the VM intact and investigate from its console.
- After a launch timeout, use `multipass list` and
  `multipass exec m3forge-k8s-01 -- cloud-init status --long`. Keep the
  existing record. Choose another VM name for an independent retry.
- For a bootstrap failure, inspect `sudo systemctl status k3s` inside the
  guest. For a controller failure, check `sudo k3s kubectl get pods -A`.
  Verify network access and release pins before retrying. Never replace
  a recorded UID just to make a check pass.
- For inspection failures, confirm direct host access to the internal VM
  address on TCP 6443 and confirm the controller rollouts. Avoid public
  port forwarding. Run inspection again to obtain a fresh token.
- After verifying cleanup, `./destroy.sh m3forge-k8s-01` requests recoverable
  deletion of that running, owned VM only. It leaves local records and
  never purges the host. Use `multipass recover m3forge-k8s-01` for recovery.

## Offline checks

Run `./test.sh`, `shellcheck -x *.sh` and `cloud-init schema -c cloud-init.yaml`.
The tests substitute Multipass and m3ctl and never launch a VM.
