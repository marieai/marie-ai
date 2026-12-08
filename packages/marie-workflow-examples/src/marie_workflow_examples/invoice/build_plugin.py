"""Package the invoice action and its standard stdio runtime for AgentExecutor."""

import argparse
from importlib.resources import files
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def build(destination: Path) -> None:
    """Build a self-contained deployment archive with no runtime downloads."""
    source = files('marie_workflow_examples.invoice')
    runtime = files('marie_plugins.runtime')
    with ZipFile(destination, 'w', compression=ZIP_DEFLATED) as archive:
        for name in ('main.py', 'marie-extension.yaml'):
            archive.writestr(name, source.joinpath('plugin', name).read_bytes())
        archive.writestr('proposal.py', source.joinpath('proposal.py').read_bytes())
        archive.writestr('requirements.txt', '')
        for name in ('__init__.py', 'runner.py', 'session.py'):
            archive.writestr(
                f'marie_plugins/runtime/{name}', runtime.joinpath(name).read_bytes()
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    build(parser.parse_args().destination)
