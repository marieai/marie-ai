from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_mock_executor_processes_without_image_or_ml_packages(tmp_path: Path) -> None:
    """Exercise the mock pool with packages excluded from the CPU image."""
    result = subprocess.run(
        [
            sys.executable,
            '-c',
            """
import asyncio
import sys

for module in ('cv2', 'torch', 'PIL', 'torchvision'):
    sys.modules[module] = None

from docarray import DocList
from marie.api.docs import AssetKeyDoc
from marie.executor.mock import IntegrationExecutorMock

worker = IntegrationExecutorMock(storage={}, device='cpu')
assert not worker.runtime_info['use_cuda']
result = asyncio.run(worker.func_extract(DocList[AssetKeyDoc]()))
assert result['processed_docs'] == 0
""",
        ],
        env={
            **os.environ,
            'HOME': str(tmp_path),
            'MARIE_DISABLE_CUDA': 'true',
            'MARIE_LOG_CONFIG': str(
                Path(__file__).resolve().parents[3]
                / 'marie/resources/logging.docker.yml'
            ),
        },
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
