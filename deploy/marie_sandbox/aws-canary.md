# AgentCore scheduled canary

Keep both routes closed until authorized test runs establish Box compatibility, artifact access boundaries, and cleanup. [Application](aws-canary.yml) and [plugin](aws-plugin-canary.yml) are separate synthetic worker fragments. Each executor accepts its own contract. Both fragments reference one release. The plugin fragment includes the extraction actions. Preserve old bindings and endpoints for recovery.

## Build the application probe

From the repository root, build the scheduled application target on the authorized CPU architecture. Use the AgentCore CLI project to publish and pin its registry digest. Record architecture, SBOM, image bytes, runtime version, account, Region, endpoint, lifecycle limits, execution role and rollback digest. The default Dockerfile target still supports the application-only Kubernetes Job.

```bash
docker buildx build --platform linux/arm64 --target scheduled \
  -f deploy/marie_sandbox/Dockerfile --load -t marie-scheduled:probe .
```

After publishing the image, use the local copy associated with the approved registry reference. Supply the runtime ARN, qualifier and configured lifetime once. Use a fresh release name for each rollout.

```bash
.venv/bin/python -m deploy.marie_sandbox.release build/aws-canary.json \
  --image "$PUBLISHED_IMAGE" --agentcore "$RUNTIME_ARN" --qualifier CANARY \
  --max-lifetime-seconds 600
```

Install the generated file at `/etc/marie/sandbox/releases/aws-canary.json` on each worker. Generate the runtime settings from that same file. This example enables only the Python application. Use an empty application mapping on a plugin-only runtime.

```bash
jq -c '{MARIE_SANDBOX_RELEASE_DIGEST: .image_digest,
        MARIE_SANDBOX_APPLICATION_PROFILES: ({python: .workloads.python} | tojson)}' \
  build/aws-canary.json
```

Apply these settings through the runtime deployment pipeline. Start exactly one server process. The [AgentCore HTTP contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html) uses port 8080 and the image supports one invocation before the session must stop.

For an authorized V2 probe, set `MARIE_AUTHORIZED_AGENTCORE_PROBE` to the approved application fragment path and independently set `MARIE_AUTHORIZED_PROBE_ARN` and `MARIE_AUTHORIZED_PROBE_DIGEST`. Run the following only with test-account authorization. The test initiates a session and attempts to stop it.

```bash
.venv/bin/python -m pytest -q tests/integration/agent/test_sandbox_agentcore_probe.py
```

Require a bounded result, denied file and network access, and independently confirmed session shutdown. Keep mixed admission disabled if the probe fails or cannot run.

## Build and qualify the mixed release

Cross-compile `packages/marie-plugin-daemon/cmd/server` for the approved target with `CGO_ENABLED=0`. In a dedicated catalog directory place the executable named `marie-plugin-daemon`, approved package ZIPs named by the daemon's canonical package digest, and Box TOML files named by their SHA-256. Use the release signing service to sign the exact bytes of `manifest.json`, an object mapping each filename to the SHA-256 of its raw file bytes. Write the raw Ed25519 signature to `manifest.sig`. Supply the independent base64 public key through `CATALOG_PUBLIC_KEY`. Keep signing keys outside the build context.

```bash
docker buildx build --platform linux/arm64 --target mixed \
  --build-context "catalog=$CATALOG_DIRECTORY" --build-arg CATALOG_PUBLIC_KEY \
  -f deploy/marie_sandbox/Dockerfile --load -t marie-scheduled:mixed .
MARIE_SANDBOX_TEST_IMAGE=marie-scheduled:mixed .venv/bin/python -m pytest -q \
  tests/integration/agent/test_sandbox_workloads.py::test_slim_image_budget
```

Set `MARIE_SANDBOX_RELEASE_DIGEST` and `MARIE_SANDBOX_PLUGIN_VERIFY_KEY` on the mixed runtime and `MARIE_SANDBOX_PLUGIN_SIGNING_KEY` on the trusted worker only. Supply raw Ed25519 keys as base64 through the appropriate deployment secret service. Enable bucket versioning and expiration of scratch versions. Configure `MARIE_SANDBOX_ARTIFACT_BUCKET` on the worker. The worker stages a unique input, signs a version-specific GET and a create-only PUT, then reads back the assigned output version and validates the receipt. The guest uses the signed capabilities only. Exclude capabilities, request bodies and storage URLs from logs and traces.

Restrict invoke and [stop](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_StopRuntimeSession.html) permissions to the deployment's runtime and endpoint. Keep a matching worker running with stop permission until recovery completes. The Marie Gateway needs no runtime permissions. Deny the runtime role document access, restrict egress externally and prohibit reusable document credentials in the session. Verify this with an unrelated-object denial and a forged callback test before enabling the direct plugin mode. Keep remote writes disabled.

Submit application and plugin attempts through the test scheduler in direct and Box releases. Retain redacted session timings, artifact versions, cancellation and worker-loss observations, costs, fallback expiry, and a clean inventory. Set `MARIE_AGENTCORE_CANARY_REPORT` and `MARIE_AGENTCORE_CANARY_DEPLOYMENT` to the independently collected run report and fragment. [The report check](../../tests/integration/agent/test_sandbox_agentcore_live.py) checks overlap, ordering and outcomes. It cannot generate or authenticate live evidence. Retain source observations for review.

On rollback, stop admission and drain attempts. Keep the original qualifiers, bindings, maximum lifetimes and stop permissions available until the recovery inventory is clear.
