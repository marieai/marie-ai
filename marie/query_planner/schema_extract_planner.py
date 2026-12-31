from __future__ import annotations

from marie.job.job_manager import increment_uuid7str
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    LlmQueryDefinition,
    NoopQueryDefinition,
    PlannerInfo,
    Query,
    QueryPlan,
    QueryType,
)

PLAN_ID = 'schema_extract'


def query_planner_schema_extract(planner_info: PlannerInfo, **kwargs) -> QueryPlan:
    """Compile document preparation and schema extraction with optional source links."""
    metadata = planner_info.metadata or {}
    run_params = metadata.get('run_params') or {}
    layout, key = run_params.get('layout'), run_params.get('key')
    if not isinstance(layout, str) or not layout or not isinstance(key, str) or not key:
        raise ValueError('schema_extract requires saved layout and key run parameters')
    if set(run_params) - {
        'layout',
        'key',
        'parse_mode',
        'processor_id',
        'document_id',
        'workspace_preview',
        'extraction_mode',
        'include_grounding',
    }:
        raise ValueError(
            'schema_extract accepts a saved profile and document identity, without inline definitions'
        )
    mode = run_params.get('extraction_mode', 'grounded')
    if mode not in ('traditional', 'grounded'):
        raise ValueError('Expected traditional extraction')
    if run_params.get('parse_mode', 'ocr') != 'ocr':
        raise ValueError('schema_extract requires OCR parsing')

    annotation = {'layout': layout, 'key': key, 'result_format': 'schema'}
    if 'include_grounding' in run_params:
        if not isinstance(run_params['include_grounding'], bool):
            raise ValueError('include_grounding must be a boolean')
        annotation['include_grounding'] = run_params['include_grounding']
    preview = run_params.get('workspace_preview', False)
    if not isinstance(preview, bool):
        raise ValueError('workspace_preview must be a boolean')
    if preview:
        if not metadata.get('organization_id') or not metadata.get('workspace_id'):
            raise ValueError('Preview requires an authenticated workspace')
        annotation['workspace_preview'] = True

    nodes = []
    definitions = [
        ('START', NoopQueryDefinition()),
        (
            'OCR',
            ExecutorEndpointQueryDefinition(
                endpoint='extract_executor://document/extract',
                params={'layout': layout, 'parse_mode': 'ocr', 'strict_result': True},
            ),
        ),
        (
            'SCHEMA EXTRACT',
            LlmQueryDefinition(
                model_name='marie-default',
                endpoint='annotator_llm://annotator/llm',
                params=annotation,
            ),
        ),
        ('END', NoopQueryDefinition()),
    ]
    for label, definition in definitions:
        nodes.append(
            Query(
                task_id=increment_uuid7str(
                    planner_info.base_id, planner_info.current_id
                ),
                query_str=f'{planner_info.current_id}: {label}',
                dependencies=[nodes[-1].task_id] if nodes else [],
                node_type=QueryType.COMPUTE,
                definition=definition,
            )
        )
        planner_info.current_id += 1
    return QueryPlan(nodes=nodes)
