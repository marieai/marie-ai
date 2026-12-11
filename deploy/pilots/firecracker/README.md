# Full-platform VM bootstrap pilots

This directory contains the recovery inputs for the December 2026 Compose and Kubernetes pilots. Both ran on Ubuntu AMD64 under QEMU/KVM. A Firecracker boot of the full platform still needs qualification. The scheduled-agent Firecracker executor has its own [deployment guide](../../firecracker/README.md).

Use the [developer bootstrap](../../../docs/runbooks/developer-bootstrap.md) for a current system. To replay a recorded run, select its pinned Marie and Studio revisions in [compatibility.yaml](compatibility.yaml). The manifest lists the patches by component, the gateway image recipe and the guest inputs for each target.

| Replay | Result |
| --- | --- |
| [Docker Compose recovery](recovery/compose/README.md) | [Compose findings and reboot checks](../../../docs/analysis/infrastructure/fresh-vm-compose-bootstrap.md) |
| [Kubernetes recovery](recovery/kubernetes/README.md) | [Kubernetes findings and reboot checks](../../../docs/analysis/infrastructure/fresh-vm-kubernetes-bootstrap.md) |

The historical Compose run skipped ClickStack. Current Studio setup requires verified ClickHouse and HyperDX access.

Check the manifest, input syntax and pinned Marie patch trees from the platform root with `python3 deploy/pilots/firecracker/scripts/verify-inputs.py` (PyYAML required). Add `--studio-git /path/to/checkout` to check the Studio patches against the recorded commit in a local Git object database. The verifier uses a temporary index.
