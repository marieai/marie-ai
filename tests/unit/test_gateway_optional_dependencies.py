import subprocess
import sys


def test_gateway_imports_without_imaging_or_ml_dependencies() -> None:
    code = """
import asyncio
import builtins
import sys

blocked = {
    "albumentations",
    "cv2",
    "graphviz",
    "imagecodecs",
    "matplotlib",
    "networkx",
    "pandas",
    "pdf2image",
    "PIL",
    "pyarrow",
    "skimage",
    "torch",
    "torchvision",
    "wand",
}
original_import = builtins.__import__

def import_without_imaging(name, *args, **kwargs):
    if name == "marie.extract" or name.startswith("marie.extract."):
        raise AssertionError(f"Gateway tried to load extraction code: {name}")
    if name.split(".", 1)[0] in blocked:
        raise ModuleNotFoundError(name)
    return original_import(name, *args, **kwargs)

builtins.__import__ = import_without_imaging

from marie.serve.runtimes.gateway.marie import MarieGateway
from marie.api.routes import create_mcp_router

assert MarieGateway.__name__ == "MarieGateway"
assert callable(create_mcp_router)
from marie.serve.runtimes.servers.marie_gateway import get_registry_info

registry = asyncio.run(get_registry_info())
assert registry["status"] == "OK"
assert registry["result"]["components"] is None
assert "planner_details" in registry["result"]["planners"]
assert not any(name == "marie.extract" or name.startswith("marie.extract.") for name in sys.modules)
assert "marie.agent" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
