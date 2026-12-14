"""Export measured sandbox artifacts for Gateways and workers at build time."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from marie.executor.agent.sandbox_contracts import Release
from marie.plugins.embedded import inspect_archive


def inventory(opt: Path, runtime: dict, image_digest: str) -> Release:
    """Measure installed Box profiles and daemon packages, without executing them."""
    workloads = {
        path.parent.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((opt / 'workloads').glob('*/box.toml'))
    }
    catalog = opt / 'marie/plugins'
    packages = {}
    for archive in sorted(catalog.glob('*.zip')):
        ref, digest = inspect_archive(str(archive))
        package = ref.removeprefix('ext.').replace('.', '/', 1)
        if package in packages or digest != f'sha256:{archive.stem}':
            raise ValueError(f'Duplicate or mismatched guest package {ref}')
        packages[package] = archive.stem
    policies = list(catalog.glob('*.toml'))
    policy = None
    if len(policies) == 1:
        policy = hashlib.sha256(policies[0].read_bytes()).hexdigest()
        if policies[0].stem != policy:
            raise ValueError('Guest Box policy does not match installed filename')
    return Release(
        runtime=runtime,
        image_digest=image_digest,
        workloads=workloads,
        packages=packages,
        box_policy=policy,
    )


def firecracker_release(assets: Path, opt: Path) -> Release:
    """Use the supervisor's exact manifest bytes and finished guest filesystem."""
    raw = (assets / 'profile.json').read_bytes()
    profile = json.loads(raw)
    if profile['capability'] != 'sandbox':
        raise ValueError('Expected a sandbox guest')
    return inventory(
        opt,
        dict(
            provider='self_hosted',
            profile=profile['profile'],
            profile_digest=hashlib.sha256(raw).hexdigest(),
        ),
        profile['rootfs_sha256'],
    )


def _docker(*args: str) -> str:
    return subprocess.check_output(['docker', *args], text=True).strip()


def cloud_release(image: str, runtime: dict, digest: str) -> Release:
    """Read an immutable local image without launching the container."""
    with TemporaryDirectory() as tmp:
        container = _docker('create', image)
        try:
            _docker('cp', f'{container}:/opt', tmp)
            return inventory(Path(tmp) / 'opt', runtime, digest)
        finally:
            _docker('container', 'rm', container)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    provider = parser.add_mutually_exclusive_group(required=True)
    provider.add_argument('--firecracker', type=Path)
    provider.add_argument('--agentcore', metavar='RUNTIME_ARN')
    provider.add_argument('--gce', type=Path, metavar='PROFILE')
    parser.add_argument('--opt', type=Path)
    parser.add_argument('--image')
    parser.add_argument('--qualifier', default='DEFAULT')
    parser.add_argument('--max-lifetime-seconds', type=int, default=28800)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh release name for each build')
    gce_profile = None
    if args.firecracker:
        if not args.opt:
            parser.error('Supply the staged guest /opt directory')
        release = firecracker_release(args.firecracker, args.opt)
    else:
        if not args.image:
            parser.error('Supply the approved local image name')
        image, arch = _docker(
            'image',
            'inspect',
            '--format',
            '{{.Id}} {{.Architecture}}',
            '--',
            args.image,
        ).split()
        if args.gce:
            from marie.executor.agent.sandbox_gce import GCEConfig

            if arch != 'arm64':
                parser.error(
                    'Expected the ARM64 image used to build the Compute Engine disk'
                )
            digest = image.removeprefix('sha256:')
            config = json.loads(args.gce.read_bytes())
            config.setdefault('release_digest', digest)
            gce_profile = GCEConfig.model_validate(config)
            if digest != gce_profile.release_digest:
                parser.error('GCE profile does not match the local image')
            runtime = dict(
                provider='gce',
                profile=args.output.stem,
                profile_digest=gce_profile.digest,
            )
        else:
            refs = json.loads(
                _docker('image', 'inspect', image, '--format', '{{json .RepoDigests}}')
            )
            digests = {ref.split('@sha256:')[1] for ref in refs or []}
            if len(digests) != 1:
                parser.error(
                    'Expected a published image with one unambiguous registry digest'
                )
            digest = digests.pop()
            runtime = dict(
                provider='agentcore',
                runtime_arn=args.agentcore,
                qualifier=args.qualifier,
                max_lifetime_seconds=args.max_lifetime_seconds,
            )
        release = cloud_release(image, runtime, digest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if gce_profile:
        with args.output.with_suffix('.gce.json').open('x') as output:
            output.write(gce_profile.model_dump_json(indent=2) + '\n')
    with args.output.open('x') as output:
        output.write(release.model_dump_json(indent=2) + '\n')


if __name__ == '__main__':
    main()
