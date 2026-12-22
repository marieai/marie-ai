"""Run the saved package with Marie's JSON turn protocol."""

import argparse
import json
from pathlib import Path

from marie.agent.package_runner import run_package


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entrypoint",
        help="Require a specific saved entry point, e.g. agent:build_agent",
    )
    args = parser.parse_args()
    try:
        manifest = json.loads(Path("manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        parser.error("Run in a Studio agent project containing manifest.json.")
    run_package(manifest, entrypoint=args.entrypoint)


if __name__ == "__main__":
    main()
