ARG APP_BASE=runtime
ARG TARGETARCH
FROM scratch AS wasmtime-amd64
ADD --checksum=sha256:a568e7d5e9beb8cd46960dd704409c7ca25d66933549601d3a4351daf4c64ede https://github.com/bytecodealliance/wasmtime/releases/download/v51.0.1/wasmtime-v51.0.1-x86_64-linux-c-api.tar.xz /runtime.tar.xz
FROM scratch AS wasmtime-arm64
ADD --checksum=sha256:5473bceff8baa3e8dea1ee9f2ff293caf46d0e6eaef2ded999bd3479d9c90bef https://github.com/bytecodealliance/wasmtime/releases/download/v51.0.1/wasmtime-v51.0.1-aarch64-linux-c-api.tar.xz /runtime.tar.xz
FROM wasmtime-${TARGETARCH} AS wasmtime-release

FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS base
ARG TARGETARCH
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN set -eu; case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
        arm64) arch=arm64; digest=1a0b21c0abd926e50a1392513eff7ad38c1c2b42fefa916c1f04d6925e2b0b88 ;; \
        amd64) arch=x86_64; digest=dbf21536f55e6f4b81897af5ac9e23504237e373e4c8c90cf0498de7b7d25f3b ;; \
        *) exit 1 ;; esac; \
    curl -fsSL "https://github.com/strands-agents/box/releases/download/v0.4.1/box-v0.4.1-linux-${arch}.tar.gz" -o /tmp/box.tgz; \
    echo "$digest  /tmp/box.tgz" | sha256sum -c -; \
    mkdir -p /opt/box; tar -xzf /tmp/box.tgz -C /opt/box; rm /tmp/box.tgz
WORKDIR /app
COPY deploy/marie_sandbox/requirements.txt .
RUN python3 -m venv /opt/runtime && /opt/runtime/bin/pip install --no-cache-dir -r requirements.txt

FROM base AS guest-build
COPY packages/marie-agent /build/marie-agent
COPY packages/marie-instrumentation /build/marie-instrumentation
RUN /opt/runtime/bin/pip install --no-cache-dir 'uv==0.11.28' \
    && python3 -m venv --copies /opt/agent \
    && UV_PROJECT_ENVIRONMENT=/opt/agent /opt/runtime/bin/uv sync --project /build/marie-agent \
        --python /usr/bin/python3 --locked --no-dev --no-editable --extra openai \
    && /opt/agent/bin/python -m ensurepip
RUN /opt/agent/bin/python -m pip install --no-deps pypdf==7.2.0
COPY packages/marie-wasm /build/marie-wasm
COPY deploy/marie_sandbox/install-wasm-runtime.sh /build/
RUN --mount=type=bind,from=wasmtime-release,source=/runtime.tar.xz,target=/build/runtime.tar.xz \
    apt-get update && apt-get install -y --no-install-recommends xz-utils && rm -rf /var/lib/apt/lists/* \
    && sh /build/install-wasm-runtime.sh /opt/agent/bin/python /build/marie-wasm /build/runtime.tar.xz \
    && /opt/agent/bin/python -m pip check \
    && /opt/agent/bin/python -IB -c 'from marie.agent import Agent, openai_model; from marie.wasm import daemon_runner'

FROM base AS runtime
COPY --from=guest-build /opt/agent /opt/agent
COPY deploy/marie_sandbox/__init__.py deploy/marie_sandbox/protocol.py deploy/marie_sandbox/workload_contract.py deploy/marie_sandbox/tool_contract.py deploy/marie_sandbox/runner.py deploy/marie_sandbox/service.py /app/marie_sandbox/
COPY deploy/marie_sandbox/profiles /opt/workloads
RUN ln -s /opt/workloads /app/marie_sandbox/profiles
COPY packages/marie-workflow-examples/src/marie_workflow_examples/invoice/extractor.py /opt/workloads/invoice/extractor.py
COPY packages/marie-wasm/nodes/compiled/http-request.wasm /opt/workloads/wasm/node.wasm
USER ubuntu
EXPOSE 8080
CMD ["/opt/runtime/bin/uvicorn", "marie_sandbox.service:agentcore_app", "--factory", "--workers", "1", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]


# APP_BASE may point at a previously verified CPU release. The legacy default
# and Kubernetes runner continue to use the application-only target below.
FROM ${APP_BASE} AS scheduled
USER root
COPY marie/organization_paths.py /app/marie/organization_paths.py
COPY deploy/marie_sandbox/service.py deploy/marie_sandbox/guest.py deploy/marie_sandbox/agent_package.py deploy/marie_sandbox/model_contract.py deploy/marie_sandbox/runner.py deploy/marie_sandbox/protocol.py deploy/marie_sandbox/workload_contract.py deploy/marie_sandbox/tool_contract.py /app/marie_sandbox/
# Keep the scheduled wire protocol and its default agent in sync on a reused base.
COPY deploy/marie_sandbox/profiles/default /opt/workloads/default
COPY deploy/marie_sandbox/profiles/repository-agent /opt/workloads/repository-agent
RUN ln -sfnT /opt/workloads /app/marie_sandbox/profiles
COPY deploy/marie_sandbox/profiles/invoice /opt/workloads/invoice
COPY packages/marie-workflow-examples/src/marie_workflow_examples/invoice/extractor.py /opt/workloads/invoice/extractor.py
RUN /opt/agent/bin/python -m pip install --no-deps pypdf==7.2.0
COPY deploy/marie_sandbox/gce/channel.py /app/marie_sandbox/gce/
RUN echo '/opt/agent/lib/python3.12/site-packages' > /opt/runtime/lib/python3.12/site-packages/agent.pth \
    && /opt/runtime/bin/python -c 'import cryptography, marie_sandbox.agent_package, marie_sandbox.gce.channel'
USER ubuntu
CMD ["/opt/runtime/bin/uvicorn", "marie_sandbox.service:scheduled_agentcore_app", "--factory", "--workers", "1", "--host", "0.0.0.0", "--port", "8080", "--timeout-graceful-shutdown", "3", "--no-access-log"]

FROM scratch AS catalog
FROM scheduled AS mixed
USER root
ARG CATALOG_PUBLIC_KEY
COPY deploy/marie_sandbox/plugin_handler.py deploy/marie_sandbox/aws_action.py /app/marie_sandbox/
RUN --mount=type=bind,from=catalog,target=/catalog \
    --mount=type=bind,source=deploy/marie_sandbox/aws_catalog.py,target=/install.py \
    /opt/runtime/bin/python /install.py "$CATALOG_PUBLIC_KEY" \
    && /opt/runtime/bin/python -c 'import marie_sandbox.aws_action'
USER ubuntu
CMD ["/opt/runtime/bin/uvicorn", "marie_sandbox.service:mixed_agentcore_app", "--factory", "--workers", "1", "--host", "0.0.0.0", "--port", "8080", "--timeout-graceful-shutdown", "3", "--no-access-log"]

FROM runtime AS application
