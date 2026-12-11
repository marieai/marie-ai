# Bootstrap a development system

## Studio and the Marie runtime

On a Linux AMD64 Docker host, open the M3 Forge AppImage once to install its bundled runtime. It supplies `m3ctl`, k3d, kubectl, Helm, the Studio and Marie charts and the image lock. The first install needs registry access. On a headless host, unpack a chart-bearing runtime release and set `M3CTL` to its `usr/lib/m3-forge/bin/m3ctl`. The launcher also finds `m3ctl` on PATH. [Runtime bundle build instructions](https://github.com/marieai/marie-studio/blob/6fae70dd385f4c0cba54f98184dbf70fe7ba8e83/packages/m3ctl/README.md#build-the-appimage-runtime-bundle)

From the Marie AI checkout, inspect local capacity and start a workspace.

```bash
./dev.sh --check
./dev.sh
```

The second command creates or reconciles the `dev` workspace through the controller and reports the Studio URL. Running it again uses the same state and release selection. Supply a workspace name to choose another instance. Controller options follow the name. For example, `./dev.sh research --state-dir /data/m3-forge` uses a separate state directory. Use the same directory for subsequent commands. Release selection, migrations and generated credentials belong to the controller.

The December 2026 pilot reached Studio login after the recovery steps for its pinned bundle. That release still needs those steps on an empty disk. Consult the compatibility manifest before replaying it. [Pilot versions and recovery](../../deploy/pilots/firecracker/README.md)

## Local services with Docker Compose

For source development against PostgreSQL, ClickHouse, HyperDX and the other shared services, use the Marie Compose installer. Run these commands from the checkout root with Docker Engine, Compose and your deployment settings available.

```bash
./deploy/bootstrap/bootstrap-marie.sh --infrastructure-only
./deploy/bootstrap/bootstrap-marie.sh --infrastructure-only --verify
```

The installer defaults to `config/.env.dev`. Supply `--env-file /absolute/path/to/deployment-settings` on both calls to choose another configuration. The first command starts the services and applies the telemetry schema. Set `HYPERDX_ADMIN_EMAIL` and `HYPERDX_ADMIN_PASSWORD` in that deployment configuration to register the first HyperDX team during installation. With both settings empty, register in the UI. With the admin settings supplied, the installer publishes the personal key and URL to `/mnt/data/marie-ai/security/hyperdx/studio/.env`. Studio on the same host picks them up automatically. Run both connection checks in the setup wizard. The infrastructure-only target leaves the gateway, executors and Studio application to their own launchers. [Compose prerequisites and service options](../../bootstrap.md) · [Telemetry setup](../docs/getting-started/deployment/docker.md#clickhouse) · [Cold-install image requirements found in the Compose pilot](../analysis/infrastructure/fresh-vm-compose-bootstrap.md)

## Prepare a host

VM provisioning and host configuration live under [infrastructure](../../infrastructure/README.md). The scheduled-agent Firecracker executor needs KVM and a delegated cgroup. Its host configuration is independent of the local Docker or k3d workspace.
