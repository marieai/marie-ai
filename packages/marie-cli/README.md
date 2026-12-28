# Marie CLI

`marie-cli` provides the command-line frontend for `marie-ai`. It contributes
`marie.cli` to the implicit PEP 420 `marie` namespace and installs the `marie`
console script.

```bash
uv add marie-cli
marie gateway --help
python -m marie gateway --help
```

The dependency direction is intentionally one-way: `marie-cli` depends on
`marie-ai`. The server distribution retains `marie/__main__.py` as a thin
launcher so source-tree commands and `python -m marie` remain stable; it imports
`marie.cli` only when that optional entry point is invoked.
Parser-schema generation and command lookup indexes used by core modules live
under `marie.parsers`; `marie.cli.export` and `marie.cli.lookup` expose those
services to CLI consumers.

The CLI wheel contains `marie/cli`, but never `marie/__init__.py` or a second
copy of `marie/__main__.py`.

## First gateway setup

The CLI reads the gateway’s PostgreSQL settings from `config/.env` under
`MARIE_DEFAULT_MOUNT`. Shell variables take precedence. Use `--env-file PATH`
to choose a different file. Run once before starting M3Forge.

```bash
marie gateway-key --bootstrap
```

Bootstrap installs the schema on an empty database and prepares `gateway-token`,
`workspace-key-secret` and `event-webhook-master-key` under `/mnt/data/marie-ai/security/m3forge/`.
To use another directory, set `M3FORGE_SECURITY_DIR` on both the CLI and M3Forge.
Store only the gateway token in the `MARIE_GATEWAY_API_KEY` secret reference. See
[Gateway credentials](../../docs/gateway-credentials.md) for setup and rotation.

## Development

The root development environment installs this package as an editable uv path
dependency. Source changes are immediately visible after `uv sync`.

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests
uv build
```
