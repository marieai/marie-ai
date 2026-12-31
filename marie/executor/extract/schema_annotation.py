from __future__ import annotations

import copy
import io
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from marie.extract.annotators.refinement_provider import ProcessingKey
from marie.organization_paths import extract_root, workspace_extract_root
from marie.prompt.schema_extraction import load_schema_definition
from marie.storage import StorageManager
from marie.utils.asset_util import s3_asset_path
from marie.utils.json import load_json_file

if TYPE_CHECKING:
    from marie.extract.annotators.llm_annotator import LLMAnnotator


def _read_schema_page_results(
    output_dir: str, source_pages: list[int], *, require_all_pages: bool = False
) -> list[dict[str, Any]]:
    results = []
    paths = list(Path(output_dir).glob('*.json'))
    if not paths:
        raise ValueError('Schema extraction produced no JSON output')
    keyed_paths = [(ProcessingKey.from_filename(path.name), path) for path in paths]
    keyed_paths.sort(key=lambda item: (item[0].page_number, item[0].unit_index or 0))
    for processing_key, path in keyed_paths:
        page_index = processing_key.page_number - 1
        if not 0 <= page_index < len(source_pages):
            raise ValueError(f'Invalid extraction output page in {path.name}')
        try:
            data = load_json_file(str(path))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f'Invalid extraction JSON output {path.name}: {exc}'
            ) from exc
        if not isinstance(data, dict):
            raise ValueError(
                f'Extraction output {path.name} must be a schema-shaped object'
            )
        results.append({'page': source_pages[page_index], 'data': data})
    if require_all_pages:
        missing_pages = sorted(
            set(source_pages) - {result['page'] for result in results}
        )
        if missing_pages:
            raise ValueError(
                f'Missing extraction output for source pages: {missing_pages}'
            )
    return results


class SchemaAnnotation:
    """Bind a saved schema and adapt standard annotation files for Workbench."""

    def __init__(
        self, parameters: dict[str, Any], root_config_dir: str, run_dir: str
    ) -> None:
        dag_id = parameters.get('dag_id')
        if not isinstance(dag_id, str) or not re.fullmatch(r'[\w-]+', dag_id):
            raise ValueError('Schema extraction requires a valid dag_id')
        ref_id, ref_type = parameters.get('ref_id'), parameters.get('ref_type')
        if (
            ref_type != 'extractor_document'
            or not isinstance(ref_id, str)
            or not ref_id
            or Path(ref_id).name != ref_id
            or '\\' in ref_id
            or '\x00' in ref_id
        ):
            raise ValueError('Schema extraction requires extractor_document identity')
        payload = parameters.get('payload') or {}
        op_params = payload.get('op_params') or {}
        include_grounding = op_params.get('include_grounding', True)
        if not isinstance(include_grounding, bool):
            raise ValueError('include_grounding must be a boolean')
        if set(op_params) - {
            'layout',
            'key',
            'model_name',  # LLM mapper metadata. The saved prompt selects the model.
            'workspace_preview',
            'include_grounding',
            'result_format',
        }:
            raise ValueError(
                'Schema extraction accepts only saved layout/key operator parameters'
            )
        layout, key = op_params.get('layout'), op_params.get('key')
        preview = op_params.get('workspace_preview', False)
        if not isinstance(preview, bool):
            raise ValueError('workspace_preview must be a boolean')
        root = (
            str(workspace_extract_root(parameters))
            if preview
            else extract_root(parameters, root_config_dir)
        )
        self.config, self.prompt, self.schema = load_schema_definition(
            root, layout, key, workspace_preview=preview
        )
        self.root = root
        self.dag_id = dag_id
        self.include_grounding = include_grounding
        self.output_dir = str(Path(run_dir) / key)
        self.result_uri = f'{s3_asset_path(ref_id, ref_type)}/extraction/{dag_id}.json'

    def persist(
        self, annotator: LLMAnnotator, source_pages: list[int], ocr: list[dict]
    ) -> str:
        """Write only this run's values and optional source locations."""
        from marie.extract.extractor.schema_extraction_result import (
            build_schema_extraction_result,
        )

        page_results = _read_schema_page_results(
            self.output_dir,
            source_pages,
            require_all_pages=annotator.processing_mode == 'per-page',
        )
        absolute_ocr = copy.deepcopy(ocr)
        for page, ocr_page in zip(source_pages, absolute_ocr):
            ocr_page['meta']['page'] = page
        result = build_schema_extraction_result(
            self.schema,
            page_results,
            absolute_ocr,
            self.dag_id,
            annotator.model_name,
            include_grounding=self.include_grounding,
        )
        if (
            StorageManager.write(
                io.BytesIO(json.dumps(result, ensure_ascii=False).encode('utf-8')),
                self.result_uri,
                overwrite=True,
            )
            is not True
        ):
            raise RuntimeError(
                f'Failed to persist extraction result to {self.result_uri}'
            )
        return self.result_uri
