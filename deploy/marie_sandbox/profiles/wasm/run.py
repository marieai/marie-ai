"""Run a manifest-bound Marie WASI component using the existing WIT host."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from marie.wasm.daemon_runner import load_component, load_config, run_execute


def main() -> None:
    payload = json.loads(json.load(sys.stdin)['task'])
    if not isinstance(payload, dict) or payload.keys() - {'input', 'env', 'ctx'}:
        raise ValueError('Expected Marie node input, env and ctx fields')
    config = load_config(str(Path(__file__).parent))
    # Eager memory initialization works with Box's standard Linux syscall policy.
    engine, component = load_component(config, memory_init_cow=False)
    # The daemon host emits component log frames on stdout. Reserve Box stdout for the result.
    with redirect_stdout(sys.stderr):
        result = run_execute(engine, component, config, payload)
    if 'error' in result:
        raise RuntimeError('Wasm component execution failed')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
