"""Check pilot inputs against the recorded release trees without changing a checkout."""

import argparse
import ast
import os
import subprocess
import tempfile
from pathlib import Path

import yaml

PILOT = Path(__file__).resolve().parents[1]
PLATFORM = PILOT.parents[2]


def check_patches(repo: Path, revision: str, patches: list[Path]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, 'GIT_INDEX_FILE': str(Path(tmp) / 'index')}
        git = ['git', '-C', str(repo)]
        subprocess.run([*git, 'read-tree', revision], env=env, check=True)
        subprocess.run(
            [*git, 'apply', '--cached', '--check', *patches], env=env, check=True
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--studio-git',
        type=Path,
        help='also check Studio patches against a Git repository containing the recorded Studio commit',
    )
    args = parser.parse_args()
    manifest = yaml.safe_load((PILOT / 'compatibility.yaml').read_text())
    repos = {'marie-ai': PLATFORM, 'studio': args.studio_git}
    for name, target in manifest['targets'].items():
        for key, value in target.items():
            if key in {'patches', 'runtime_bundle_version'}:
                continue
            path = PILOT / value
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.suffix == '.yaml':
                yaml.safe_load(path.read_text())
            elif path.suffix == '.conf':
                subprocess.run(['sh', '-n', path], check=True)
            elif path.suffix == '.py':
                ast.parse(path.read_text(), filename=str(path))
        for component, files in target['patches'].items():
            patches = [PILOT / f for f in files]
            repo = repos[component]
            if repo is None:
                subprocess.run(
                    ['git', 'apply', '--stat', *patches],
                    cwd=PLATFORM,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                print(
                    f'{name}/{component}: patch syntax checked (use --studio-git to check the pinned tree)'
                )
            else:
                revision = manifest['components'][component]
                check_patches(repo, revision, patches)
                print(
                    f'{name}/{component}: {len(patches)} patches apply to {revision[:12]}'
                )


if __name__ == '__main__':
    main()
