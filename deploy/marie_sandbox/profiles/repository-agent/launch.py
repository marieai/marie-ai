"""Start the one verified package mounted for this isolated attempt."""

import json
import runpy
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
manifest = root / 'manifest.json'
if manifest.is_file():
    from marie.agent.package_runner import run_package

    run_package(json.loads(manifest.read_bytes()))
else:
    # Only verified first-format packages have an embedded launcher.
    (module,) = root.iterdir()
    runpy.run_module(module.name, run_name='__main__', alter_sys=True)
