# Fresh VM bootstrap test · Kubernetes

This pilot exercises the local Kubernetes developer install of Marie AI and Marie Studio. The host-side controller inside a dedicated Ubuntu guest creates a k3d/K3s cluster and installs the two Helm components as a platform release. Its [pilot configuration](../../../deploy/pilots/firecracker/recovery/kubernetes/pilot.conf) defines the workspace, port, executor profile, runtime location and state directory. Controller-generated credentials, volumes, kubeconfig and the VM disk belong to this pilot. The [Compose pilot](fresh-vm-compose-bootstrap.md) has a separate VM and configuration.

**Result, 2026-12-10.** The stock controller created the cluster and infrastructure, then failed in the Studio migration hook. After the namespace-scoped repairs below, `m3ctl instance create` returned `ready`, phase `active`, with `created=false`. Studio login, internal gateway reachability and retained workspace identity passed before and after reboot. [Open the live Studio](http://kube-pilot.m3.localhost:3310)

[Setup commands and recovery inputs](../../../deploy/pilots/firecracker/recovery/kubernetes/README.md)

## What failed on the fresh disk

| Stage | Live evidence | Change exercised in the Kubernetes guest |
| --- | --- | --- |
| Infrastructure | Nine infrastructure pods came up and seven local-path PVCs bound. The controller completed infrastructure. The PostgreSQL database-init Job completed, but both `marie_runtime.scope` and the Studio bootstrap receipt were absent. | Retained the namespace, release, credentials and PVCs for the retries. |
| Studio image | The stock catalog’s September Studio image exited with `ENOENT` in the migration hook. A filesystem probe inside that exact image found neither the shared identity SQL nor the automation migration read by the chart. Helm revision 2 failed and rolled back to deployed revision 3. | Pinned the combined Studio image for the checkout, `sha-6fae70d`, AMD64 digest `sha256:09317e95f915dd2000c080edc65691f2f22dec8ae72b59c5859c18bc96c4a3ca`. Both files were present. [Image catalog change](../../../deploy/pilots/firecracker/patches/kubernetes/studio-image.patch) |
| Database handoff | The matched image's guard returned `P0001`. Running the prerequisite SQL against the same database identified the missing `marie_runtime.scope`. Loading the packaged SQL into `postgres` exposed a second guard refusal. Its inventory included three PostGIS composite relations and the `spatial_ref_sys` primary-key index. | Created a dedicated `marie_platform` from `template0` and ran the ordered chart SQL there. Used the same database for Studio, gateway and executor. The unmodified Studio guard recorded identity `m3-kube-pilot/m3-kube-pilot`, phase `complete`, with 66 resolved entries. [One-shot schema Job](../../../deploy/pilots/firecracker/recovery/kubernetes/runtime-schema-job.yaml) · [Controller database wiring](../../../deploy/pilots/firecracker/patches/kubernetes/controller-database.patch) · [Workload configuration](../../../deploy/pilots/firecracker/patches/kubernetes/workload-database.patch) |
| Workload startup | Both the gateway and executor rejected missing runtime API keys. The stock gateway subsequently failed to execute the packaged cron SQL at its unbound `%s` placeholder. The older binary lacks the matching parameterized cron initializer. | Generated two namespace-local keys and used the chart’s `global.gatewayAuth.existingSecret` setting. Built the gateway from a newer published digest with the matching cron initializer, Pillow and portalocker, and pushed the derived image only to the guest registry. [Key generation](../../../deploy/pilots/firecracker/scripts/create-runtime-keys.py) · [Chart secret reference](../../../deploy/pilots/firecracker/patches/kubernetes/runtime-auth.patch) · [Gateway Dockerfile](../../../deploy/pilots/firecracker/recovery/kubernetes/gateway.Dockerfile) · [Guest registry image lock](../../../deploy/pilots/firecracker/patches/kubernetes/gateway-image.patch) |
| First login | All workloads became Ready. Studio reached the gateway by service DNS. The first unattended setup created the admin, then failed at `seedTools` because it sent the request without an authenticated session. | Chromium signed in with the generated admin and opened Overview and Workflow Runs. An authenticated controller retry reconciled Studio defaults. HyperDX initially rejected registration/sign-in. Its frontend probe was green while its backend logged DocumentDB connection refusals. Restarting HyperDX after the database was reachable restored sign-in. One retry received HTTP 502 while the provider configuration rolled Studio. The final create then completed the Studio setup stage. |

The derived gateway used base digest `sha256:b79be8e4661c2b5f622deeda4f4e1c84a2022dd8d467bd8b95faeddd517f0683` plus Pillow 12.3.0 and portalocker 3.2.0. Its guest-registry manifest was `sha256:3c765aed291f57683daff83c46c84bf1a1a2b72a2bfd3e9474cc0d5da4978eac`. An initial live image override used a tag plus digest. Aligning it to Helm’s digest-only spelling resolved a field-ownership conflict on the next reconcile. The stable release uses the saved configuration.

The pilot used the controller's default executor profile and the locked 10.2 GiB compressed executor image. The running Deployment selected `/etc/marie/config/service/extract/marie-extract-4.0.0.yml`, which configures `TextExtractionExecutorMock` for the extraction handler. Executor readiness cannot qualify real document extraction. The active chart also sets queued LLM dispatch to false. [Packaged executor definition](../../../deploy/helm/charts/marie/charts/executor/files/service/extract/marie-extract-4.0.0.yml)

## Retained state and release gates

The repaired release reached seven Ready Deployments and five Ready StatefulSets. An administrator logged into Studio in Chromium. Its application pod received HTTP 200 from `http://m3-kube-pilot-server:51000/status`. The subsequent full guest OS reboot changed the Linux boot ID. Docker restarted K3s, its load balancer and the local registry. All twelve workloads returned to readiness without operator restarts. The workstation SSH tunnel was reopened.

After reboot Chromium logged into Overview again and the Studio-to-gateway request returned 200. Repeating `m3ctl instance create` again reported `ready`, `active`, and `created=false`. All six stages passed, including active reconciliation, storage inventory and Studio setup. A comparison matched the admin and organization IDs, one registered Gitea OAuth client, three workspace Git revisions, the full migration receipt and all eight PVC UIDs and volume names. This exercises persistence on the same disk. Interactive Git OAuth, off-host restore, an external Kubernetes cluster and an actual extracted document remain untested.

The tightened schema fixture was exercised independently on a new `template0` database in the same guest. All 133 input files matched the packaged-source manifest checksum `3f8271c07e1a755f2cd2a35c6dbb4512e8b422928ea33cc28bd95380300bf3b9`, and the Job completed. A separate Job aimed at the populated platform database refused it before executing SQL. The extra verification database is confined to this pilot.

| Release owner | Acceptance gate |
| --- | --- |
| Marie AI packaging | Publish a gateway whose Python dependencies and scheduler SQL match the chart. Supply a real executor and model set, then process and retrieve a known document through Studio. |
| Marie Studio and m3ctl | Pin a matching Studio image, generate runtime keys once, provision the dedicated DB and ordered SQL, authenticate the first-run seed procedures and tolerate provider/backend startup and Studio rollout on the first unattended attempt. |
| Infrastructure qualification | Run a corrected published bundle against a second blank VM, repeat the install, and restore to another disk. Keep local Kubernetes, existing-cluster Helm and Compose configurations independently testable. |

## Platform launcher verification

The launcher in Marie AI revision `81359122` completed all six stages on the retained workspace with the qualified runtime bundle. It reported `ready`, `active` and `created=false`. A controller built from Studio revision `c56e8b31` also returned `ready` from `instance setup` against those same running services. Its fresh-install and interrupted-install tests cover publishing the HyperDX key before Studio checks alert access and signing in before seeding. The full-platform empty-disk check still requires a new chart-bearing release. [Developer bootstrap](../../runbooks/developer-bootstrap.md)

## Access the running pilot

Open [Kubernetes Studio](http://kube-pilot.m3.localhost:3310) or [Kubernetes Gitea](http://git-kube-pilot.m3.localhost:3310) in a browser on the workstation that hosts the VM. [Compose Studio](http://localhost:3300) remains on its original port. The workstation directory for the Kubernetes VM, private SSH configuration, build inputs and recovered runtime bundles is `/data/marie-kubernetes-vm.egnhwxEp`.

To display just the disposable Studio login locally, run the following from that directory. The guest holds its own credentials.

```bash
ssh -F ssh-config marie-kube-lab '. ~/recovery.conf; "$M3_TOOLS/m3ctl" instance access "$M3_WORKSPACE" --state-dir "$M3_STATE" --show-secrets --json' |
  python3 -c 'import json,sys; print("\n".join(c["label"]+" "+c["value"] for e in json.load(sys.stdin)["publicEndpoints"] if e["name"]=="M3 Forge Studio" for c in e["credentials"]))'
```

To reopen the local tunnel after a guest reboot, run this from the same workstation directory when port 3310 is free.

```bash
ssh -F ssh-config -fN -M -S "$PWD/kube-forward" -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:3310:127.0.0.1:3310 marie-kube-lab
```
