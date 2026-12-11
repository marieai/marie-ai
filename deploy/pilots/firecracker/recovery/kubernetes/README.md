# Replay the Kubernetes bootstrap pilot

These commands reproduce the December 2026 VM pilot against its pinned product revisions. The guest paths, image digests and recovery order belong to that run. [Pilot results](../../../../../docs/analysis/infrastructure/fresh-vm-kubernetes-bootstrap.md)

## Reproduce the cluster

1. Start an Ubuntu 24.04 AMD64 VM with Docker Engine and a user authorized to use that daemon. This test used KVM, eight vCPUs, 24 GiB RAM, a 160 GiB sparse disk and no GPU. The signed Noble base image matched SHA-256 `04e8f2461a16a44e78a370284471f29616cdd9baf1893df25807b71f985b6c94`. Docker 29.1.3 initially reported zero containers. OpenTofu provisioning and installation into an existing external cluster are separate tests.
2. Package the chart from Marie AI `4633574fa7b18474d45b6545e61e96de2957aec0` and the Studio chart and controller from `6fae70dd385f4c0cba54f98184dbf70fe7ba8e83`. This run used committed sources, Helm package and the repository's chart-bearing `m3-runtime-bundle` builder with its AMD64 bootstrap image catalog. Validate the archive checksum and unpack under `~/runtime`. [Bundle build instructions](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/packages/m3ctl/README.md) · [Image catalog](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/packages/m3ctl/runtime/bootstrap-image-catalog.yaml)
3. Copy `pilot.conf` into the guest. Run the following in the guest as the Docker-enabled user. The first initialization created the cluster and registry. The second reported both creations false, and the same node returned Ready with K3s `v1.36.2+k3s1`. The controller reported 15 image-lock entries and GPU disabled.

```sh
. ~/pilot.conf
"$M3_TOOLS/m3ctl" system init --state-dir "$M3_STATE" --ingress-port "$M3_INGRESS_PORT" --json
"$M3_TOOLS/m3ctl" system init --state-dir "$M3_STATE" --ingress-port "$M3_INGRESS_PORT" --json
"$M3_TOOLS/kubectl" --kubeconfig "$M3_STATE/cluster/kubeconfig" --context k3d-m3-forge-local get nodes
"$M3_TOOLS/m3ctl" instance create "$M3_WORKSPACE" --state-dir "$M3_STATE" \
  --blueprint "$M3_BLUEPRINT" --executor-profile "$M3_EXECUTOR_PROFILE" --timeout 8m --json
```

The guest’s ingress port 3310 is forwarded only to workstation loopback. Its workspace hostname is `kube-pilot.m3.localhost`, with Gitea at `git-kube-pilot.m3.localhost`. Private Kubernetes API and registry ports stay inside the VM.

## Inputs and commands from the recovery

Use a disposable guest and the pinned commits above. Apply the two Studio patches to the staged Studio checkout and the three Marie patches to the staged Marie checkout. The product repositories in the workstation remain the source of the stock behavior. Rebuild the controller and both component charts with the patched inputs. The runtime builder must consume the patched Studio catalog. In this run the catalog file was supplied separately via `--image-catalog`.

1. With the local cluster initialized, build [the gateway Dockerfile](gateway.Dockerfile) in the guest and push it as `127.0.0.1:8500/pilot/gateway:matched`. Substitute the resulting manifest digest in the Marie image patch when rebuilding elsewhere. Kubernetes pulls it through `k3d-m3-forge-registry:5000`. Check the rebuilt bundle's SHA-256 before unpacking into `~/runtime-qualified`.
2. Copy `pilot.conf`, `recovery.conf`, `runtime-schema-job.yaml` and [the key generator](../../scripts/create-runtime-keys.py) into the guest home. After the stock installer has reached infrastructure and released its lock, verify the target namespace is `m3-kube-pilot`. On this pilot PostgreSQL volume we used the following commands. The baseline Job is intended for the fresh dedicated database. The saved Job checks a SHA-256 manifest of the 133 ordered SQL inputs against the chart source and requires an empty application catalog. It prints each applied filename. The glob order follows the release’s [packaged schema fixture](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/deploy/helm/charts/m3forge/tests/verify-bootstrap-database.sh). If it fails mid-load, inspect the failed file and partially applied SQL before another attempt.
3. Source the [recovery configuration](recovery.conf) for subsequent controller operations. It retains the same state and selects the repaired bundle. The stock config continues to select the original bundle.

```sh
. ~/pilot.conf
k() { "$M3_TOOLS/kubectl" --kubeconfig "$M3_STATE/cluster/kubeconfig" --context k3d-m3-forge-local "$@"; }
k -n m3-kube-pilot exec m3-kube-pilot-postgresql-0 -- createdb -U postgres -T template0 marie_platform
k create -f runtime-schema-job.yaml
k -n m3-kube-pilot wait --for=condition=complete job/pilot-platform-runtime-schema --timeout=90s
python3 create-runtime-keys.py
. ~/recovery.conf
"$M3_TOOLS/m3ctl" instance create "$M3_WORKSPACE" --state-dir "$M3_STATE" \
  --blueprint "$M3_BLUEPRINT" --executor-profile "$M3_EXECUTOR_PROFILE" --timeout 8m --json
```

These are the recorded recovery inputs for this namespace. The original stock attempt and the diagnostic SQL applied to `postgres` remain on this disk. The final applications use `marie_platform`. A second blank VM has yet to exercise the entire corrected sequence. Use a fresh Job name and a newly prepared empty test database for independent schema trials. A previously completed Job cannot establish that the current inputs ran again.
