"""Start the one verified package mounted for this isolated attempt."""

import runpy
import sys
from pathlib import Path

root = Path(sys.argv[1])
(module,) = root.iterdir()
sys.path.insert(0, str(root))
runpy.run_module(module.name, run_name='__main__', alter_sys=True)
