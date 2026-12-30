from marie.logging_core.predefined import default_logger as logger
from marie.query_planner.agent_tool_review_planner import (
    PLAN_ID as AGENT_TOOL_REVIEW_PLAN_ID,
)
from marie.query_planner.agent_tool_review_planner import (
    query_planner_agent_tool_review,
)
from marie.query_planner.agent_turn import plan_agent_turn
from marie.query_planner.base import QueryPlanRegistry
from marie.query_planner.kb_datasource_sync_planner import (
    query_planner_kb_datasource_sync,
)
from marie.query_planner.kb_indexing_planner import PLAN_ID as KB_INDEXING_PLAN_ID
from marie.query_planner.kb_indexing_planner import (
    query_planner_kb_index_content,
    query_planner_kb_indexing,
)
from marie.query_planner.kb_repository_planner import (
    query_planner_kb_repository,
    query_planner_repository_management,
)
from marie.query_planner.model import QueryPlannersConf
from marie.query_planner.observability_pipeline_planner import (
    query_planner_observability,
)
from marie.query_planner.ocr_planner import PLAN_ID as EXTRACT_PLAN_ID
from marie.query_planner.ocr_planner import query_planner_extract
from marie.query_planner.schema_extract_planner import PLAN_ID as SCHEMA_EXTRACT_PLAN_ID
from marie.query_planner.schema_extract_planner import query_planner_schema_extract


def register_from_module(planner_module: str) -> None:
    """
    Registers a planner from the specified module.

    :param planner_module: The name of the module to register the planner from.
    :type planner_module: str
    :return: None
    """
    return QueryPlanRegistry.register_from_module(planner_module)


def register_all_known_planners(query_planners_conf: QueryPlannersConf):
    """
    Registers all known query planners in the QueryPlanRegistry.
    Query Planners are effectivery DAGS(Directed Acyclic Graph) definitions.

    This function is responsible for registering all the available query
    planners to the QueryPlanRegistry using their specific identifiers and
    corresponding implementations. It ensures that the planners are
    available to be used in the query execution framework.

    Additionally, dynamically loads and registers query planners from
    external modules based on their identifiers, and supports loading
    planners from wheel packages with persistent directory watching.

    :param query_planners_conf: Configuration containing planner modules and wheel settings
    :return: None
    """
    logger.info("Registering all known planners")

    QueryPlanRegistry.register(
        AGENT_TOOL_REVIEW_PLAN_ID, query_planner_agent_tool_review
    )
    QueryPlanRegistry.register("agent_turn", plan_agent_turn)
    QueryPlanRegistry.register(EXTRACT_PLAN_ID, query_planner_extract)
    QueryPlanRegistry.register(KB_INDEXING_PLAN_ID, query_planner_kb_indexing)
    QueryPlanRegistry.register('kb_index_content', query_planner_kb_index_content)
    QueryPlanRegistry.register('kb_datasource_sync', query_planner_kb_datasource_sync)
    QueryPlanRegistry.register('observability_log_query', query_planner_observability)
    QueryPlanRegistry.register('kb_repository_refresh', query_planner_kb_repository)
    QueryPlanRegistry.register(
        'repository_management', query_planner_repository_management
    )
    QueryPlanRegistry.register(SCHEMA_EXTRACT_PLAN_ID, query_planner_schema_extract)
    result = QueryPlanRegistry.initialize_from_config(query_planners_conf)

    logger.info("Planner initialization results:")
    logger.info(f"  Loaded modules: {result['loaded']}")
    if result["failed"]:
        logger.error(f"  Failed modules: {result['failed']}")
        raise ModuleNotFoundError(f"Failed to load modules: {result['failed']}")
    else:
        logger.info(f"  Failed modules: {result['failed']}")
    logger.info(f"  Wheel results: {result['wheel_results']}")
    logger.info(f"  Total planners: {result['total_planners']}")

    # Log all discovered planners
    logger.info("Discovered all known query planners")
    planners = QueryPlanRegistry.list_planners()
    for planner in planners:
        logger.info(f" - {planner}")
