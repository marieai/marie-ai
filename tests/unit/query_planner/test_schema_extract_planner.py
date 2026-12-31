import pytest

from marie.query_planner.base import PlannerInfo


def test_schema_extract_planner_routes_ocr_then_configured_annotation() -> None:
    from marie.query_planner.schema_extract_planner import query_planner_schema_extract

    plan = query_planner_schema_extract(
        PlannerInfo(
            name='schema_extract',
            base_id='0' * 32,
            metadata={
                'run_params': {
                    'layout': 'claims',
                    'key': 'extract',
                    'parse_mode': 'ocr',
                }
            },
        )
    )
    _, ocr, extract, end = plan.nodes
    assert ocr.definition.endpoint == 'extract_executor://document/extract'
    assert ocr.definition.params == {
        'layout': 'claims',
        'parse_mode': 'ocr',
        'strict_result': True,
    }
    assert extract.definition.endpoint == 'annotator_llm://annotator/llm'
    assert extract.definition.method == 'LLM'
    assert extract.definition.model_name == 'marie-default'
    assert extract.definition.params == {
        'layout': 'claims',
        'key': 'extract',
        'result_format': 'schema',
    }
    assert extract.dependencies == [ocr.task_id]
    assert end.dependencies == [extract.task_id]


@pytest.mark.parametrize(
    'run_params',
    [
        {},
        {'layout': 'claims'},
        {'key': 'extract'},
        {'layout': 'claims', 'key': 'extract', 'extractor_schema': {}},
        {'layout': 'claims', 'key': 'extract', 'prompt': 'inline'},
    ],
)
def test_schema_extract_requires_saved_profile_and_rejects_inline_definitions(
    run_params,
) -> None:
    from marie.query_planner.schema_extract_planner import query_planner_schema_extract

    with pytest.raises(ValueError):
        query_planner_schema_extract(
            PlannerInfo(
                name='schema_extract',
                base_id='0' * 32,
                metadata={'run_params': run_params},
            )
        )


def test_builtin_registration_makes_schema_extract_available(monkeypatch) -> None:
    from marie.query_planner.base import QueryPlanRegistry
    from marie.query_planner.builtin import register_all_known_planners
    from marie.query_planner.model import QueryPlannersConf

    monkeypatch.setattr(QueryPlanRegistry, '_plans', {})
    monkeypatch.setattr(QueryPlanRegistry, '_metadata', {})
    monkeypatch.setattr(QueryPlanRegistry, '_id_to_name', {})
    register_all_known_planners(QueryPlannersConf(planners=[]))
    assert 'schema_extract' in QueryPlanRegistry.list_planners()


def test_workspace_preview_is_only_passed_to_schema_annotation() -> None:
    from marie.query_planner.schema_extract_planner import query_planner_schema_extract

    info = PlannerInfo(
        name='schema_extract',
        base_id='0' * 32,
        metadata={
            'organization_id': '00000000-0000-4000-8000-000000000001',
            'workspace_id': '00000000-0000-4000-8000-000000000002',
            'run_params': {
                'layout': 'claims',
                'key': 'extract',
                'workspace_preview': True,
            },
        },
    )
    plan = query_planner_schema_extract(info)
    assert 'workspace_preview' not in plan.nodes[1].definition.params
    assert plan.nodes[2].definition.params == {
        'layout': 'claims',
        'key': 'extract',
        'workspace_preview': True,
        'result_format': 'schema',
    }
    del info.metadata['workspace_id']
    with pytest.raises(ValueError, match='workspace'):
        query_planner_schema_extract(info)


def test_agentic_extraction_is_not_planned() -> None:
    from marie.query_planner.schema_extract_planner import query_planner_schema_extract

    params = {'layout': 'claims', 'key': 'extract', 'extraction_mode': 'agentic'}
    info = PlannerInfo(
        name='schema_extract', base_id='0' * 32, metadata={'run_params': params}
    )
    with pytest.raises(ValueError, match='traditional'):
        query_planner_schema_extract(info)
    params.update(extraction_mode='traditional', agent_ref='inline')
    with pytest.raises(ValueError, match='saved profile'):
        query_planner_schema_extract(info)


@pytest.mark.parametrize('mode', ['grounded', 'traditional'])
@pytest.mark.parametrize('grounding', [True, False])
def test_source_links_do_not_change_document_preparation(
    mode: str, grounding: bool
) -> None:
    from marie.query_planner.schema_extract_planner import query_planner_schema_extract

    params = {
        'layout': 'claims',
        'key': 'extract',
        'extraction_mode': mode,
        'parse_mode': 'ocr',
        'include_grounding': grounding,
    }
    info = PlannerInfo(
        name='schema_extract', base_id='0' * 32, metadata={'run_params': params}
    )
    _, prepare, extract, _ = query_planner_schema_extract(info).nodes
    assert extract.dependencies == [prepare.task_id]
    assert prepare.definition.params['parse_mode'] == 'ocr'
    assert extract.definition.params['include_grounding'] is grounding
    assert extract.definition.endpoint == 'annotator_llm://annotator/llm'
    info.metadata['run_params']['include_grounding'] = 'false'
    with pytest.raises(ValueError, match='include_grounding'):
        query_planner_schema_extract(info)
