# Fresh VM bootstrap test · Docker Compose

**2026-12-10 · local KVM pilot.** Test what a developer gets when installing Marie AI and Marie Studio on an empty Ubuntu machine. The target is Docker Compose. A subsequent [Kubernetes VM pilot](fresh-vm-kubernetes-bootstrap.md) tested the other target. OpenTofu was outside this live run.

**Result.** The stock Marie AI bootstrap exited 1. Studio’s source-build attempt also exited 1, but its staged checkout was incomplete. A clean Studio source install remains unverified. After guest-only repairs, Chromium signed into Marie Studio and opened Overview with Workflow Runs. Both the guest and the Studio container received HTTP 200 from the Marie gateway. This CPU-only run demonstrated interactive login, service readiness and same-disk persistence with the guest repairs. Document processing still requires a qualified executor and models.

[Setup commands and recovery inputs](../../../deploy/pilots/firecracker/recovery/compose/README.md)

## Stock run

The Marie bootstrap selected gateway `5.2.5-cpu` and extract `5.2.5-cuda`, proceeded past image availability and gateway Python import checks, and created `marie_default`. It exited 1 during the first Compose pull. The guest Docker daemon reported pull access denied for `docker.io/minio/mc:latest`. It reached the registry and downloaded the matching Marie gateway, so this was a concrete image dependency failure on the anonymous install path. The image checks did not exercise GPU allocation. The bootstrap stopped before launching the extract service. [Object-store Compose file](../../../Dockerfiles/docker-compose.s3.yml)

## Recovery inputs

The guest-only retry used the MinIO image from Marie’s AMD64 Helm values for the server and client, `coollabsio/minio@sha256:4f75fd76598afa23919555d1363e1fb13c632d9bcd4ce8edcf21d3cca2ed0579`. This image includes both binaries. Valkey's setup utility generated a fresh server ACL and client URL on the guest. The retry selected `--no-extract` to test the gateway, infrastructure and Studio independently of GPU provisioning. The published Studio tag `marieai/m3-forge:sha-6fae70d` resolved to `sha256:3c595acf6c91b0bd58e13d7a7852dc7994a4fa732b4e1087495dc5f4f90fd7fc`. Its filesystem contains the compiled UI, Prisma CLI and shared identity prerequisite migration. [MinIO release selection](../../../deploy/helm/charts/marie/values-appimage.yaml) · [Digest overlay](../../../deploy/helm/charts/marie/values-appimage-amd64.yaml) · [Valkey setup](../../../Dockerfiles/valkey/README.md)

## Results by installation step

| Step | Observation during successive attempts | Recovery exercised in the guest |
| --- | --- | --- |
| Object store and PostgreSQL | The anonymous MinIO client pull stopped the first run. After substituting the Helm MinIO image, the forced PostgreSQL build failed with exit 100 because apt could not install the pinned repack package. | Used the pinned MinIO image in the server, client and bootstrap verifier. Used its bundled `mc ready` for the health check. Removed the forced database build and pulled the project's PostgreSQL image at `sha256:e6d41884e1b091dd56546ead502027c660f5c90cdfa8d78c5ec253dd6868c106`. [Database Compose](../../../Dockerfiles/docker-compose.storage.yml) · [Package pin](../../../Dockerfiles/postgres/Dockerfile) |
| Core services | PostgreSQL 17.12 answered SQL, RabbitMQ and etcd passed their native probes, authenticated ClickHouse returned 1, Valkey passed its health script, and MinIO answered HTTP 200. Its client setup exited 0. | Gitea initially answered its health route but returned 404 for the version API while the installer was unlocked. With installation locked, its version API, authenticated admin request and OAuth client registration succeeded. [Gitea Compose](../../../Dockerfiles/docker-compose.gitea.yml) |
| Studio source build | The production Compose build stopped in the API. The test archive excluded every directory named `secrets/`, including TypeScript source imported by the API. This failure cannot establish whether the full source checkout builds. An independent frontend build reached Vite and failed to resolve `core/classification`. | The frontend Dockerfile starts the UI build without an explicit compile of the workspace package’s exported `dist` files. This is a candidate cause pending a complete build context. Recovered with the published combined Studio image tagged for the tested commit. Used it for both the guarded one-shot migration and the application. [Frontend Dockerfile](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/docker/frontend.Dockerfile) · [Core exports](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/packages/core/package.json) |
| Shared database | Studio's prerequisite reported missing `marie_runtime.scope`. After applying the canonical Marie SQL, the guard separately refused the pre-populated `postgres` database. It contained a non-extension function in `public`. | Created an empty `marie_platform` database, applied the ordered Marie SQL, then ran the guarded Studio bootstrap. Both products point to that database. The receipt recorded `compose/marie-lab`, phase `complete`, and 66 resolved migration entries. A rerun returned `already_initialized`. The guard stayed enabled. [Database qualification fixture](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/deploy/helm/charts/m3forge/tests/verify-bootstrap-database.sh) · [Bootstrap guard](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/deploy/helm/charts/m3forge/files/bootstrap-database.cjs) |
| Gateway | The sample configuration referenced optional planner paths and packages absent on the guest. After disabling those entries, the published CPU image hit missing `PIL` and `portalocker` imports. On the blank database, default queued dispatch then refused startup without a registered dispatch policy. | Supplied the guest's actual service addresses and generated API keys, used the built-in planners, and derived a guest image from gateway digest `sha256:b79be8e4661c2b5f622deeda4f4e1c84a2022dd8d467bd8b95faeddd517f0683` with Pillow 12.3.0 and portalocker 3.2.0. Selected documented bootstrap mode `LLM_QUEUE_ENABLED=false` and started no queued producers. The gateway answered `/status` from the guest and from Studio across the Docker bridge. [Gateway Compose](../../../Dockerfiles/docker-compose.gateway.yml) · [Dispatch bootstrap guidance](../../../marie/serve/runtimes/gateway/marie/llm_dispatch_runtime.py) |
| Studio onboarding | The API authenticated a new administrator. Workspace initialization then failed on its default path under `/mnt/data`. | Mounted a dedicated guest directory writable by the container's UID 1000 at `/mnt/data/marie-ai`. Setup initialized the prompt, query-plan and webapp Git repositories, completed its seed and setup steps, and returned `setupRequired=false`. Chromium submitted the login form and opened Overview and Workflow Runs. [Setup router](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/packages/api/src/server/trpc/routers/setup.router.ts) |
| Extraction | Docker's GPU capability probe exited 125. The published extract definition requests NVIDIA, and the guest model directory was empty. | Used `--no-extract` for recovery. A real document submitted through Studio and retrieved after executor completion remains a release gate. [Extraction Compose](../../../Dockerfiles/docker-compose.extract.yml) |

## Reboot and migration replay

A second run of the guarded migration returned `already_initialized`. Before rebooting, the test recorded a digest over the entire migration receipt, the signed-in user and active organization IDs, the three workspace Git HEADs and the registered Gitea OAuth client ID. After a full guest OS reboot, the kernel boot ID changed and the digest matched. The test authenticated again, observed exactly one matching OAuth client, and received HTTP 200 from the gateway inside Studio. Chromium again logged in and reached Overview and Workflow Runs. PostgreSQL and etcd came back automatically in this run. All services recovered automatically. The workstation SSH forward was reopened.

After reboot, Docker reported healthy for Studio, gateway, Gitea, MinIO, Valkey and ClickHouse (restart policy `unless-stopped`), and for PostgreSQL and etcd (`on-failure`). RabbitMQ (`unless-stopped`) passed its native ping. Both one-shot containers, MinIO setup and Studio migrate, remained exited with code 0 (restart policy `no`). The recovered Marie verifier passed the infrastructure checks and gateway status. It returned 1 because its image comparison expected the released tag and the guest was running the derived image.

The digest establishes same-disk persistence for the listed identities and Git revisions. MinIO object contents, ClickHouse rows, RabbitMQ messages and Valkey keys were outside that comparison. A second blank-disk install of a corrected release, a full installer rerun, restoration from backup, Gitea's interactive OAuth callback and a completed document job remain unverified. The Kubernetes target has its own [cold-install evidence](fresh-vm-kubernetes-bootstrap.md).

## What to change before calling this a developer install

1. Publish a matched Compose release. Pin pullable server, setup and Studio images, install all gateway runtime imports during image builds, and select a gateway configuration that starts on an empty installation. Exercise anonymous pulls with an empty cache.
2. Have the installer create a dedicated shared database, apply the matching Marie runtime SQL, and run Studio's guarded bootstrap before starting Studio. Generate credentials once. Provision Gitea and Studio's writable directories and verify each service from the network where its client runs.
3. Treat CPU bootstrap and real document processing as separate acceptance checks. Run the same installer on a second fresh guest with the selected executor's hardware and model bundle. Sign into Studio, submit a known document, verify its result, then rerun the installer and repeat the check after reboot and restore.
4. Let OpenTofu create the next VM and its disk. Give cloud-init or Ansible the guest prerequisites, then invoke the same packaged Compose installer developers run locally. Keep `m3ctl` on the Kubernetes path. [Two-target design](opentofu-full-stack-bootstrap.md)

## Fresh ClickHouse volume check

Marie AI revision `81359122` initialized the pinned ClickHouse container with empty data and log volumes on a private Compose network. The `clickhouse-query-schema` job succeeded twice. The deployment account could read `telemetry.spans`, and the catalog contained the expected log, span and gauge tables. Both ClickHouse and HyperDX validation also returned success from the running Studio setup API. The empty-volume check covered the ClickHouse service. [Telemetry setup](../../docs/getting-started/deployment/docker.md#clickhouse)

## Use this pilot from the workstation

Open [Marie Studio](http://localhost:3300) on the machine running the VM. The SSH forward binds only to host loopback. The guest account and application credentials are separate. To retrieve the disposable Studio email and password locally, run the following on that workstation.

```bash
cd /data/marie-compose-vm.suAIBqcK
ssh -F ssh-config marie-compose-lab 'cat ~/lab-studio-admin'
```

The run directory also contains the verified base image, guest overlay, cloud-init seed and the exact staging and recovery scripts used. The live test data resides on the guest overlay. Raw diagnostics stay under `~/proof` in the guest. Keep its generated credential files and private SSH identity out of version control. To reopen the forwards after the guest or workstation restarts, use the following command if the local listeners are free. The Gitea browser port is 13301 because this workstation already has a listener on 3001.

```bash
cd /data/marie-compose-vm.suAIBqcK
ssh -F ssh-config -fN -M -S "$PWD/studio-forward" -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:3300:127.0.0.1:3300 \
  -L 127.0.0.1:13301:127.0.0.1:3001 marie-compose-lab
```

To release the VM’s 16 GiB RAM when testing is finished, run `ssh -F ssh-config marie-compose-lab sudo poweroff` from the run directory. The guest disk stays there.
