# Test the Marie slim image on Kubernetes

Run a single fixed Python task in Strands Box on your own Linux cluster. The Job uses the same [Marie Sandbox image](../Dockerfile) as the AgentCore application. It overrides the server command and calls [Marie’s runner](../runner.py) once. It needs no AWS account, model credentials, Marie Gateway, Service, socket or daemon. The [Job template](job.yaml) contains the complete input and checks.

This is an application compatibility test. Kubernetes schedules a Pod on an eligible node. This example supplies neither a fresh VM per attempt nor Marie scheduler admission. Use only the synthetic task. Kubernetes can start a Job's program more than once even with retries disabled. [Kubernetes Job behavior](https://kubernetes.io/docs/concepts/workloads/controllers/job/)

## Prepare a test namespace

Use Bash, jq, and a kubectl client compatible with the cluster. Choose a dedicated test namespace and isolated node pool with no attached workload identity, no automatic sidecar injection, and enforced network rules denying Pod ingress, egress and access to instance metadata. Arrange image pulls through the node or namespace. The program makes no network calls. The example selects Linux and CPU architecture. Add your pool label under `nodeSelector` in the template if the cluster also hosts other workloads.

Check worker kernels, storage, container runtime and Pod admission as well as API support. The [Strands EKS example](https://github.com/strands-agents/box/tree/main/examples/cloud-deployments/eks) reports success on specific ARM64 EKS 1.33 and 1.35 workers. Marie uses its own pinned Box release. Qualify each node type independently. [Upstream cluster baseline](https://github.com/strands-agents/box/blob/main/docs/user/tutorials/eks.md#cluster-baseline) · [Kubernetes user namespace prerequisites](https://kubernetes.io/docs/concepts/workloads/pods/user-namespaces/)

| Setting | Purpose |
| --- | --- |
| `hostUsers: false` | Map Pod user IDs into a separate user namespace. |
| `procMount: Unmasked` | Let Box mount its inner process filesystem. |
| Outer `seccompProfile.type: Unconfined` | Allow sandbox setup syscalls for this compatibility test. |

The last two settings relax outer container protections. Obtain approval for this test environment. If admission rejects them, stop and review the node and namespace policy. Keep the cluster defaults intact. The container runs as UID/GID 1000, drops all capabilities, disables privilege escalation and service account token mounting, and uses a read-only root with disposable scratch space in `/tmp`.

## Select a Marie image

Run from the **marie-ai repository root**. Reuse the immutable digest of a published slim image if available. Otherwise substitute a registry and build the architecture your nodes run. Choose `arm64` for Arm nodes or `amd64` for x86-64.

```bash
arch=amd64
repo=registry.example.org/marie/marie-sandbox
metadata=$(mktemp)
docker buildx build --platform "linux/$arch" \
  -f deploy/marie_sandbox/Dockerfile -t "$repo:cluster-check-$arch" \
  --metadata-file "$metadata" --push .
image="$repo@$(jq -er '."containerimage.digest"' "$metadata")"
```

Use a registry manifest digest. A local Docker image ID identifies the image configuration. To use an existing release, set `image` to the registry reference including `@sha256:…` and set `arch` to its matching architecture. These are shell variables for the example.

## Review, check admission and run

```bash
check=deploy/marie_sandbox/kubernetes/run.sh
"$check" --render "$image" "$arch"

context=my-test-cluster
namespace=marie-box-test
kubectl --context="$context" get nodes -o wide
"$check" --check "$image" "$arch" "$context" "$namespace"
"$check" --run "$image" "$arch" "$context" "$namespace"
```

`--render` works offline. `--check` performs a server dry run of the Job only. `--run` repeats that check, creates a uniquely named Job, inspects the returned template and the observed Pod, and verifies its exit and logs. It requests deletion if the observed isolation settings differ. Admission policy must protect the Pod at creation because post-create inspection can race startup. The caller needs Job create/delete, Pod list/get and Pod log access. Node inspection is optional.

A passing run ends with `{"text": "42", "controller_file": "inaccessible"}`. The controller reads its own source file. The installed Python workload must fail to open that file before returning 42. This checks one concrete filesystem boundary. It leaves plugin installation, Wasm, model access and tenant isolation for separate tests.

## Diagnose and clean up

Use the printed Job name. Inspect events for image pull, admission or scheduling errors. A preserved template alone cannot prove that the worker can start Box. Check runtime support for nested namespaces and the node's security policy if the workload fails. Record the registry digest, assigned node, kernel, container runtime, cluster version and observed result.

```bash
job=marie-box-check-REPLACE
kubectl --context="$context" -n "$namespace" describe job "$job"
kubectl --context="$context" -n "$namespace" describe pods -l "batch.kubernetes.io/job-name=$job"
kubectl --context="$context" -n "$namespace" logs "job/$job" -c sandbox
kubectl --context="$context" -n "$namespace" delete job "$job" --ignore-not-found
```

The Job requests zero retries, a 180-second active deadline and automatic removal 600 seconds after finishing. If you interrupt the script, use the same cleanup command. Each new run requests another Job.
