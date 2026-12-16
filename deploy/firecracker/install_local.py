"""Install the single-user Firecracker guest for AgentExecutor."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy.firecracker.profile import LOCAL_PROFILE, load_profile
from marie.executor.agent.sandbox_contracts import Release


def _verify(assets: Path) -> None:
    path = assets / 'releases' / f'{LOCAL_PROFILE}.json'
    release = Release.model_validate_json(path.read_bytes())
    if release.runtime.provider != 'self_hosted':
        raise ValueError(f'Expected a self-hosted release at {path}')
    manifest = load_profile(assets, release.runtime.profile_digest)
    if (
        release.runtime.profile != LOCAL_PROFILE
        or manifest['profile'] != LOCAL_PROFILE
        or manifest['rootfs_sha256'] != release.image_digest
        or 'repository-agent' not in release.workloads
        or not os.access(assets / 'firecracker', os.X_OK)
    ):
        raise ValueError(f'Invalid local Firecracker installation at {assets}')


def install(directory: Path) -> None:
    """Build and verify a guest before making it visible to the worker."""
    if not directory.is_absolute() or directory.is_symlink():
        raise ValueError('Choose an absolute, dedicated directory for AgentExecutor.')
    if os.getuid() == 0:
        raise ValueError('Run as the worker user without sudo.')
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.stat().st_uid != os.getuid():
        raise ValueError('Run as the non-root worker user who owns the directory.')
    assets = directory / 'assets'
    if assets.is_symlink():
        raise ValueError(f'Expected a directory at {assets}, found a symlink.')
    if not any(directory.iterdir()):
        directory.chmod(0o700)
    if directory.stat().st_mode & 0o077:
        raise ValueError(f'Use a private directory with mode 0700. Check {directory}.')
    if assets.exists() and any(assets.iterdir()):
        try:
            _verify(assets)
        except (OSError, ValueError) as exc:
            raise ValueError(
                f'Existing assets failed verification. Choose a fresh directory or '
                f'restore the previous installation. No files changed. {exc}'
            ) from exc
        print(f'Existing guest verified at {assets}')
        return

    repo = Path(__file__).resolve().parents[2]
    with TemporaryDirectory(prefix='.install-', dir=directory) as tmp:
        stage = Path(tmp)
        image = stage / 'image.id'
        subprocess.run(
            [
                'docker',
                'build',
                '--platform',
                'linux/amd64',
                '--target',
                'application',
                '--iidfile',
                image,
                '-f',
                'deploy/marie_sandbox/Dockerfile',
                '.',
            ],
            cwd=repo,
            check=True,
        )
        output = stage / 'assets'
        subprocess.run(
            [
                repo / 'deploy/firecracker/build-image.sh',
                output,
                '--sandbox',
                image.read_text().strip(),
                LOCAL_PROFILE,
            ],
            cwd=repo,
            check=True,
        )
        _verify(output)
        output.rename(assets)
    print(f'Installed guest at {assets}')


def main() -> None:
    """Use the same destination as the IDE or accept an explicit path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'directory', nargs='?', default=os.getenv('MARIE_LOCAL_FIRECRACKER_DIR')
    )
    args = parser.parse_args()
    if not args.directory:
        parser.error('Supply a directory or set MARIE_LOCAL_FIRECRACKER_DIR.')
    directory = Path(args.directory)
    try:
        install(directory)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Installation failed at {directory}: {exc}\n')
    print(f'AgentExecutor setting: MARIE_LOCAL_FIRECRACKER_DIR={directory}')


if __name__ == '__main__':
    main()
