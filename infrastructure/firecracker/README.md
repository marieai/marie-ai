# Firecracker execution hosts

The scheduled-agent supervisor runs on x86_64 Linux with KVM. On a systemd host, the following commands create its worker socket group, runtime directory and persistent state directory using the paths in the deployment example. Run from the platform checkout on the execution host.

```sh
sudo install -m 0644 infrastructure/firecracker/sysusers.d/marie-firecracker.conf /etc/sysusers.d/
sudo install -m 0644 infrastructure/firecracker/tmpfiles.d/marie-firecracker.conf /etc/tmpfiles.d/
sudo systemd-sysusers marie-firecracker.conf
sudo systemd-tmpfiles --create marie-firecracker.conf
getent group marie-firecracker
```

Give the executor access to that group and use its numeric GID for the supervisor’s `--worker-gid`. Reserve a disjoint non-root identity range for the VM slots. Delegate a cgroup-v2 subtree with `cpu`, `memory` and `pids` enabled in its `cgroup.subtree_control`. Pass the subtree to `--cgroup-parent`. The deployment guide covers the signed guest image, service credentials and startup checks. [Firecracker supervisor deployment](../../deploy/firecracker/README.md#operate-the-supervisor)
