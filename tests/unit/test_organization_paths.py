from pathlib import Path
from uuid import uuid4

import pytest
from marie.prompt.template import PromptTemplate

from marie.constants import DEFAULT_TENANT_UUID
from marie.executor.extract.util import layout_config
from marie.organization_paths import extract_root
from marie.query_planner.mapper import get_mapper_config


def test_organization_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('MARIE_DEFAULT_MOUNT', str(tmp_path))
    shared = tmp_path / 'config' / 'extract'
    (shared / 'base').mkdir(parents=True)
    (shared / 'base' / 'mapper.yml').write_text('owner: global')
    roots = {}
    for _ in range(2):
        org = str(uuid4())
        root = Path(
            extract_root(
                {'organization_id': org, 'workspace_id': str(uuid4())}, str(shared)
            )
        )
        assert (
            root
            == tmp_path
            / 'organizations'
            / org
            / DEFAULT_TENANT_UUID
            / 'config'
            / 'extract'
        )
        roots[org] = root
        with pytest.raises(FileNotFoundError):
            get_mapper_config(str(root), 'same')
        (root / 'base').mkdir(parents=True)
        for name in ('mapper.yml', 'base-config.yml', 'field-config.yml'):
            (root / 'base' / name).write_text(f'owner: {org}')
        (root / 'base' / 'prompt.txt').write_text(org)
        layout = root / 'TID-same' / 'annotator'
        layout.mkdir(parents=True)
        (layout / 'config.yml').write_text('enabled: true\ngrounding: {}')
    for org, root in roots.items():
        assert get_mapper_config(str(root), 'same').owner == org
        assert layout_config(str(root), 'same').owner == org
        prompt = PromptTemplate.from_file_with_fallback(
            'prompt.txt', prompt_dir=str(root / 'TID-same' / 'annotator')
        )
        assert prompt.render() == org
        with pytest.raises(ValueError):
            get_mapper_config(str(root), 'x/../../another')
        with pytest.raises(ValueError):
            layout_config(str(root), 'x/../../another')


def test_require_scheduled_identity() -> None:
    assert extract_root({}, 'standalone') == 'standalone'
    for params in (
        {'run_owner': 'worker'},
        {'organization_id': '../bad'},
        {'organization_id': DEFAULT_TENANT_UUID},
    ):
        with pytest.raises(ValueError):
            extract_root(params, 'standalone')
