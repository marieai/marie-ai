# VM image builds

Place validated Packer definitions for host images here. The Compose and Kubernetes pilots booted a signed Ubuntu Noble AMD64 cloud image. Its tested digest is recorded in the [pilot compatibility manifest](../../deploy/pilots/firecracker/compatibility.yaml). The scheduled-agent guest has a separate image builder in [deploy/firecracker](../../deploy/firecracker/build-image.sh).
