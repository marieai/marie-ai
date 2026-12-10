import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf, read_write
from omegaconf.errors import ReadonlyConfigError
from yaml import YAMLError

from marie.query_planner.mapper import get_mapper_config


def test_mapper_reuses_yaml_and_reloads_base_and_layout(
    tmp_path: Path, monkeypatch
) -> None:
    base = tmp_path / 'base' / 'mapper.yml'
    override = tmp_path / 'TID-reports' / 'mapper.yml'
    base.parent.mkdir()
    override.parent.mkdir()
    base.write_text(
        'model_executors: {summary: alpha, extract: first}\nserverless_executor: local\n'
    )
    load = Mock(wraps=OmegaConf.load)
    monkeypatch.setattr(OmegaConf, 'load', load)

    def config():
        return get_mapper_config(str(tmp_path), 'reports')

    initial = config()
    assert initial.model_executors.summary == 'alpha'
    with pytest.raises(ReadonlyConfigError):
        initial.serverless_executor = 'changed'
    with read_write(initial):
        initial.serverless_executor = 'changed'
    assert config().serverless_executor == 'local'
    assert load.call_count == 1

    override.write_text('model_executors: {summary: override}\n')
    assert config().model_executors == {'summary': 'override', 'extract': 'first'}
    calls = load.call_count
    assert config().model_executors.summary == 'override' and load.call_count == calls

    timestamp = base.stat()
    base.write_text(base.read_text().replace('first', 'again'))
    os.utime(base, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
    assert config().model_executors == {'summary': 'override', 'extract': 'again'}
    replacement = override.with_suffix('.tmp')
    replacement.write_text('model_executors: {summary: replaced}\n')
    replacement.replace(override)
    assert config().model_executors.summary == 'replaced'
    override.write_text('model_executors: [unterminated')
    with pytest.raises(YAMLError, match='TID-reports/mapper.yml'):
        config()
    override.unlink()
    assert config().model_executors == {'summary': 'alpha', 'extract': 'again'}
    base.unlink()
    with pytest.raises(FileNotFoundError, match='Base mapper configuration not found'):
        config()
    base.write_text('model_executors: {summary: restored}\n')
    assert config().model_executors.summary == 'restored'


def test_layout_merge_observes_current_resolver_value(
    tmp_path: Path, monkeypatch
) -> None:
    base = tmp_path / 'base' / 'mapper.yml'
    layout = tmp_path / 'TID-reports' / 'mapper.yml'
    base.parent.mkdir()
    layout.parent.mkdir()
    base.write_text('model_executors: ${oc.create:${oc.env:MAPPER_TEST_EXECUTORS}}\n')
    layout.write_text('model_executors: {summary: override}\n')

    for executor in ('first', 'second'):
        monkeypatch.setenv('MAPPER_TEST_EXECUTORS', '{"extract": "' + executor + '"}')
        config = get_mapper_config(str(tmp_path), 'reports')
        assert config.model_executors == {'extract': executor, 'summary': 'override'}
        assert OmegaConf.is_readonly(config)
