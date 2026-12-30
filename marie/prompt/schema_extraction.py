from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from jsonschema import SchemaError
from jsonschema.validators import validator_for

from marie.prompt import PromptTemplate
from marie.utils.json import load_json_file


def _checked(path: Path) -> Path:
    if path.resolve() != path:
        raise ValueError('Linked files are not supported in workspace previews')
    return path


def _load_saved_prompt(
    root: Path, layout: str, key: str
) -> tuple[dict[str, Any], PromptTemplate]:
    """Load a saved Studio prompt without executing config resolvers or Python hooks."""
    directory = root / f'TID-{layout}' / 'annotator'
    config = yaml.safe_load(
        _checked(directory / 'config.yml').read_text(encoding='utf-8')
    )
    if not isinstance(config, dict) or not isinstance(config.get('annotators'), dict):
        raise ValueError('Expected a saved annotator configuration')
    annotator = config['annotators'].get(key)
    if (
        not isinstance(annotator, dict)
        or annotator.get('annotator_type', 'llm') != 'llm'
    ):
        raise ValueError(f'Invalid workspace LLM annotator: {key}')
    model = annotator.get('model_config')
    if not isinstance(model, dict):
        raise ValueError('Expected a saved model configuration')
    if (
        annotator.get('output_transform')
        or annotator.get('response_handler')
        or model.get('refine_prompt_path')
    ):
        raise ValueError(
            'Custom processing hooks and refinement files require a published profile'
        )
    filename = model.get('prompt_path')
    if (
        not isinstance(filename, str)
        or not re.fullmatch(r'(?:\./)?[\w/-]+(?:\.[\w-]+)*\.j2', filename)
        or Path(filename).is_absolute()
    ):
        raise ValueError('Expected a relative workspace prompt path')
    prompt_path = _checked(directory / filename)
    if not prompt_path.is_file():
        prompt_path = _checked(root / 'base' / filename)
    for folder in (directory, root / 'base'):
        _checked((folder / filename).with_suffix('.output.json'))
    system = _checked(prompt_path.with_suffix('.sys.j2'))
    if 'system_prompt_text' not in model and system.is_file():
        model['system_prompt_text'] = system.read_text(encoding='utf-8').strip()
    # Studio generates document prompts without a table detection stage.
    annotator.setdefault('mode', 'per-page')
    prompt = PromptTemplate(
        prompt_path.read_text(encoding='utf-8').strip(),
        file_path=str(prompt_path),
        name=f'{key}-prompt',
        sandboxed=True,
    )
    return annotator, prompt


_SCHEMA_PLACEHOLDER = re.compile(r'{{\s*EXTRACTOR_SCHEMA\s*}}')
_SCHEMA_SECTION = (
    'Return a JSON object that matches this JSON Schema:\n{{ EXTRACTOR_SCHEMA }}\n'
)


def load_schema_definition(
    root_config_dir: str, layout: str, key: str, *, workspace_preview: bool = False
) -> tuple[dict[str, Any], PromptTemplate, dict[str, Any]]:
    """Bind the saved output schema to a prompt in a checked extraction root."""
    if (
        not isinstance(layout, str)
        or not re.fullmatch(r'[\w.-]+', layout)
        or layout in {'.', '..'}
    ):
        raise ValueError('Schema extraction requires a valid configured layout')
    if (
        not isinstance(key, str)
        or not re.fullmatch(r'[\w.-]+', key)
        or key in {'.', '..'}
    ):
        raise ValueError('Schema extraction requires a configured annotator key')
    prompt_dir = Path(root_config_dir) / f'TID-{layout}' / 'annotator'
    if workspace_preview:
        conf, prompt = _load_saved_prompt(Path(root_config_dir), layout, key)
    else:
        from omegaconf import OmegaConf

        from marie.executor.extract.util import layout_config

        cfg = layout_config(root_config_dir, layout)
        if key not in cfg.annotators:
            raise ValueError(f'Invalid annotator key: {key}')
        conf = OmegaConf.to_container(cfg.annotators[key], resolve=True)
    conf['name'] = key
    if not conf.get('enabled', True):
        raise ValueError(f"Schema extraction annotator '{key}' is disabled")
    model_config = conf.get('model_config', {})
    if model_config.get('expect_output') != 'json':
        raise ValueError('Schema extraction requires model_config.expect_output: json')
    if not workspace_preview:
        prompt = PromptTemplate.from_file_with_fallback(
            model_config.get('prompt_path'),
            prompt_dir=str(prompt_dir),
            layout_id=layout,
            name=f'{key}-prompt',
        )
    resolved_prompt = Path(prompt.file_path)
    base_dir = Path(root_config_dir) / 'base'
    relative_prompt = resolved_prompt.relative_to(
        prompt_dir if resolved_prompt.is_relative_to(prompt_dir) else base_dir
    )
    companion = relative_prompt.with_suffix('.output.json')
    candidates = [prompt_dir / companion, base_dir / companion]
    schema_path = next((path for path in candidates if path.is_file()), None)
    if schema_path is None:
        raise ValueError(f'Missing saved output schema; expected {candidates[0]}')
    try:
        schema_config = load_json_file(str(schema_path))
        schema = schema_config.get('schema', schema_config)
        if not isinstance(schema, dict) or schema.get('type') != 'object':
            raise ValueError('output schema must describe an object')
        validator_for(schema).check_schema(schema)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        SchemaError,
        ValueError,
        AttributeError,
    ) as exc:
        raise ValueError(f'Invalid saved output schema {schema_path}: {exc}') from exc
    source = prompt.source
    # The saved schema is the field definition, so the model always sees it,
    # even when a prompt was written without the placeholder.
    if not _SCHEMA_PLACEHOLDER.search(source):
        source = f'{source.rstrip()}\n\n{_SCHEMA_SECTION}'
    prompt = prompt.fork(
        source=source,
        defaults={'EXTRACTOR_SCHEMA': json.dumps(schema, ensure_ascii=False)},
    )
    return conf, prompt, schema
