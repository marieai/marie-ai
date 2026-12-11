# Platform infrastructure

Start here when preparing a host or a VM for Marie. Developers who already have a Linux Docker host can go directly to the [developer bootstrap](../docs/runbooks/developer-bootstrap.md).

| Location | Purpose |
| --- | --- |
| [ansible/](ansible/README.md) | Host provisioning, Proxmox, etcd and GPU node configuration |
| [firecracker/](firecracker/README.md) | Worker group, socket directory and persistent supervisor state on execution hosts |
| [terraform/modules/](terraform/modules/README.md) | Shared Terraform and OpenTofu modules |
| [terraform/environments/](terraform/environments/README.md) | Per-environment provisioning and state |
| [packer/](packer/README.md) | VM base-image builds |

The existing VM provisioning entry point is the [Proxmox playbook](ansible/playbook/provision-proxmox.yml). The Terraform and Packer directories describe where future validated configurations belong. The recorded bootstrap pilots used the Ubuntu cloud image directly.

Existing operators can keep running commands from the legacy `ansible/` directory with their local inventory and vault files. To switch to `infrastructure/ansible/`, bring your operator-managed files to that directory first. The playbook wrappers load settings from the working directory.
