"""Application behavior supplied by profiles installed with the sandbox runtime."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Literal

OutputFormat = Literal['text', 'json']
MAX_TEXT_BYTES = 64 * 1024


@dataclass(frozen=True)
class WorkloadContract:
    binding_kind: Literal['application', 'repository_agent'] = 'application'
    model: bool = False
    session: bool = False
    required_output: OutputFormat | None = None
    max_input_bytes: int = MAX_TEXT_BYTES
    payload_field: str | None = None
    task_fields: frozenset[str] = frozenset()
    normalize_task: Callable[[dict], dict] | None = None
    validate_deployment: Callable[[str, str, Path | None], None] | None = None
    run_review: Callable[..., Awaitable[dict]] | None = None
    input_root_setting: str | None = None


_PLAIN = WorkloadContract()


@cache
def installed_contracts() -> dict[str, WorkloadContract]:
    # Only inventory modules from the deployment's own runtime package.
    # Organization packages and job fields never choose a Python import.
    root = Path(__file__).with_name('profiles')
    if not root.is_dir():
        raise RuntimeError('Sandbox workload profiles are missing')
    return {
        path.parent.name: import_module(
            f'{__package__}.profiles.{path.parent.name}.contract'
        ).CONTRACT
        for path in sorted(root.glob('*/contract.py'))
    }


def contract_for(workload: object) -> WorkloadContract:
    return (
        installed_contracts().get(workload, _PLAIN)
        if isinstance(workload, str)
        else _PLAIN
    )
