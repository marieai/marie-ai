"""Exercise the Marie slim Job example without a Kubernetes context."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[4] / 'deploy/marie_sandbox/kubernetes/run.sh'
IMAGE = 'registry.example.org:5000/marie/sandbox@sha256:' + 'f' * 64


@pytest.mark.parametrize('arch', ['amd64', 'arm64'])
def test_slim_job_template(arch: str) -> None:
    job = yaml.safe_load(subprocess.check_output([SCRIPT, '--render', IMAGE, arch]))
    assert job['kind'] == 'Job'
    assert job['spec']['backoffLimit'] == 0
    pod = job['spec']['template']['spec']
    assert pod['nodeSelector']['kubernetes.io/arch'] == arch
    assert pod['hostUsers'] is False
    assert pod['automountServiceAccountToken'] is False
    (container,) = pod['containers']
    assert container['image'] == IMAGE
    assert container['command'] == ['/opt/runtime/bin/python', '-B', '-c']
    compile(container['args'][0], 'job.yaml', 'exec')


@pytest.mark.skipif(not shutil.which('jq'), reason='Job admission check needs jq')
@pytest.mark.parametrize('removed', [None, 'hostUsers', 'procMount', 'seccompProfile'])
def test_check_job_admission(tmp_path: Path, removed: str | None) -> None:
    job = yaml.safe_load(subprocess.check_output([SCRIPT, '--render', IMAGE, 'amd64']))
    pod = job['spec']['template']['spec']
    if removed == 'hostUsers':
        del pod[removed]
    elif removed:
        del pod['containers'][0]['securityContext'][removed]

    (tmp_path / 'response.json').write_text(json.dumps(job))
    kubectl = tmp_path / 'kubectl'
    kubectl.write_text(
        '#!/bin/sh\n'
        'case "$*" in\n'
        '  *"create --dry-run=server"*) cat response.json ;;\n'
        '  *) exit 99 ;;\n'
        'esac\n'
    )
    kubectl.chmod(0o755)
    result = subprocess.run(
        [SCRIPT, '--check', IMAGE, 'amd64', 'test-context', 'test-namespace'],
        cwd=tmp_path,
        env={**os.environ, 'PATH': f'{tmp_path}:{os.environ["PATH"]}'},
        text=True,
        capture_output=True,
        timeout=5,
    )
    if removed:
        assert result.returncode == 1
        assert 'Unexpected Job dry-run settings' in result.stderr
    else:
        assert result.returncode == 0
