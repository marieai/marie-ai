import copy
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional, Tuple

from marie.logging_core.predefined import default_logger as logger
from marie.query_planner.hitl import HITL_DEFINITIONS
from marie.query_planner.planner import (
    PlannerInfo,
    compute_job_levels,
    plan_to_yaml,
    query_planner,
    topological_sort,
)
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.models import WorkInfo
from marie.utils.types import to_bool

from marie.constants import (
    __default_extract_dir__,
)
from marie.organization_paths import organization_root
from marie.query_planner.base import (
    NoopQueryDefinition,
    Query,
    QueryPlan,
)
from marie.query_planner.mapper import JobMetadata, has_mapper_config

_mapper_warnings_shown = set()


def get_node_from_dag(work_id: str, dag: QueryPlan) -> Query:
    """Return the node with the given ID, raising ValueError when absent."""
    for node in dag.nodes:
        if node.task_id == work_id:
            return node
    raise ValueError(f"Node with ID {work_id} not found in DAG")


def _is_noop_query_definition(node: Query) -> bool:
    return isinstance(node.definition, NoopQueryDefinition)


def _is_branch_query_definition(node: Query) -> bool:
    from marie.query_planner.branching import (
        BranchQueryDefinition,
        PythonBranchQueryDefinition,
        SwitchQueryDefinition,
    )

    return isinstance(
        node.definition,
        (BranchQueryDefinition, SwitchQueryDefinition, PythonBranchQueryDefinition),
    )


def query_plan_work_items(work_info: WorkInfo) -> tuple[QueryPlan, list[WorkInfo]]:
    """Build a query plan and independent work items from a submission."""
    query_planner_name = work_info.data.get("metadata", {}).get(
        "planner", work_info.name
    )

    extract_dir = __default_extract_dir__
    if work_info._organization_id:
        extract_dir = str(
            organization_root(work_info._organization_id) / 'config' / 'extract'
        )

    planner_info = PlannerInfo(
        name=query_planner_name,
        base_id=work_info.id,
        metadata=work_info.data.get("metadata", {}),
    )
    event_plan = getattr(work_info, '_event_plan', None)
    plan = event_plan if event_plan is not None else query_planner(planner_info)
    if to_bool(os.getenv("MARIE_DEBUG_QUERY_PLANNER"), False):
        plan_to_yaml(plan)

    sorted_nodes = topological_sort(plan)
    job_levels = compute_job_levels(sorted_nodes, plan)

    # Children persist the compiled operators, not another copy of the plan.
    template = work_info
    if event_plan is not None:
        template = work_info.model_copy()
        template._event_plan = None
    dag_nodes = []
    node_dict = {node.task_id: node for node in plan.nodes}

    # Preserve user's explicit endpoint override from submission metadata.
    # The user may specify any endpoint on a given executor (e.g., /hello-direct,
    # /document/extract-direct, /custom/path) — the path is arbitrary.
    original_on = work_info.data.get('metadata', {}).get('on')

    for i, task_id in enumerate(sorted_nodes):
        node = node_dict.get(task_id)
        wi = copy.deepcopy(template)
        wi.id = node.task_id
        wi.job_level = job_levels[task_id]

        # Always use mapper config - will fall back to base config if layout-specific doesn't exist
        meta = JobMetadata.from_task(node, query_planner_name, extract_dir=extract_dir)
        meta_dict = meta.model_dump()  # need plain dict
        metadata = meta_dict["metadata"]
        # Studio resolves private agent selections with the submitting user's permissions.
        agent_models = wi.data['metadata'].pop('agent_models', {})
        package_ids = wi.data['metadata'].pop('agent_packages', [])
        op = metadata.get('op_params') or {}
        if (
            metadata.get('on') == 'agent_executor://agent/execute'
            and isinstance(package_ids, list)
            and op.get('agent_id')
            and op['agent_id'] in package_ids
        ):
            op.pop('model', None)
            op.update(workload='repository-agent', store_response=True)
        elif (
            metadata.get('on') == 'agent_executor://agent/execute'
            and isinstance(agent_models, dict)
            and op.get('agent_id') in agent_models
        ):
            model = agent_models[op.pop('agent_id')]
            op.pop('model', None)
            if model is not None:
                op['model'] = model
        wi.data['metadata'].update(metadata)

        # Restore user's endpoint override when it targets the same executor.
        # Match on executor name only — the endpoint path is the user's choice.
        if (
            original_on
            and '://' in original_on
            and node.definition.method not in HITL_DEFINITIONS
        ):
            planner_on = metadata.get('on', '')
            if '://' in planner_on:
                original_executor = original_on.split('://', 1)[0]
                planner_executor = planner_on.split('://', 1)[0]
                if original_executor == planner_executor:
                    wi.data['metadata']['on'] = original_on

        # Log info about mapper config usage (only once per planner)
        if query_planner_name not in _mapper_warnings_shown:
            if has_mapper_config(extract_dir, query_planner_name):
                logger.debug(
                    f"Using layout-specific mapper configuration for {query_planner_name}"
                )
            else:
                logger.info(
                    f"No layout-specific mapper configuration found for {query_planner_name}, "
                    "using base mapper configuration."
                )
            _mapper_warnings_shown.add(query_planner_name)

        if i == 0:
            if node.dependencies:
                raise ValueError(
                    f"Root node has dependencies: {node.dependencies}, expected none"
                )
            wi.dependencies = []
        else:
            wi.dependencies = node.dependencies
        dag_nodes.append(wi)

    return plan, dag_nodes


async def debug_candidates_and_plan(
    candidates_wi: list[WorkInfo],
    planned: list[Tuple[str, WorkInfo]],
    pick_slots: dict[str, int],
    active_dags: dict[str, QueryPlan],
    frontier: MemoryFrontier,
) -> None:
    """
    Debugs and writes candidates and planned jobs to a file if the
    environment variable `MARIE_DEBUG_QUERY_PLANNER` is set.

    :param candidates_wi: A list of work info objects that are candidates for planning.
    :param planned: A list of tuples containing entrypoint and work info for planned jobs.
    :param pick_slots: The slots available for planning.
    :param active_dags: A dictionary of active DAGs with their IDs as keys.
    :param frontier: The memory frontier containing job states and information.
    """
    if not to_bool(os.getenv("MARIE_DEBUG_QUERY_PLANNER"), False):
        return

    os.makedirs("/tmp/marie/plans", exist_ok=True)
    # timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

    debug_file_path = f"/tmp/marie/plans/candidates_plan_debug_{timestamp}.txt"

    def _get_executor_from_work_info(work_info: Optional[WorkInfo]) -> str:
        """Extracts the executor name from a WorkInfo object."""
        if not work_info or not work_info.data:
            return "UNKNOWN"
        endpoint = work_info.data.get("metadata", {}).get("on", "")
        if not endpoint:
            return "UNKNOWN"
        if "://" in endpoint:
            return endpoint.split("://", 1)[0]
        return endpoint

    try:
        with open(debug_file_path, 'w') as debug_file:
            # debug_file.write("Nodes:\n")
            debug_file.write("\n\n")
            debug_file.write("Slots:\n")
            debug_file.write(json.dumps(pick_slots, indent=4))
            debug_file.write("\n\n")

            debug_file.write("Memory Frontier State:\n")
            frontier_summary = await frontier.summary(detail=True)
            debug_file.write(json.dumps(frontier_summary, indent=4))
            debug_file.write("\n\n")

            debug_file.write("Candidate Work Items:\n")
            for work_info in candidates_wi:
                debug_file.write(
                    f"Work ID: {work_info.id}, "
                    f"Priority: {work_info.priority}, "
                    f"Job Level: {work_info.job_level}, "
                    f"DAG ID: {work_info.dag_id}\n"
                )

            debug_file.write("\n\n")
            debug_file.write("Planned Jobs:\n")
            for entrypoint, work_info in planned:
                debug_file.write(
                    f"Entrypoint: {entrypoint}, "
                    f"Work ID: {work_info.id}, "
                    f"Priority: {work_info.priority}, "
                    f"Job Level: {work_info.job_level}, "
                    f"DAG ID: {work_info.dag_id}\n"
                )
            debug_file.write("\n\n")

            debug_file.write("Active DAG Completion States:\n")
            active_dag_ids = sorted(list(active_dags.keys()))

            for dag_id in active_dag_ids:
                dag_plan = active_dags.get(dag_id)
                if not dag_plan:
                    debug_file.write(
                        f"  DAG ID: {dag_id} - Plan not found in active_dags\n\n"
                    )
                    continue

                try:
                    sorted_node_ids = topological_sort(dag_plan)
                    node_map = {node.task_id: node for node in dag_plan.nodes}

                    total_nodes = len(sorted_node_ids)
                    completed_nodes = 0

                    debug_file.write(f"  DAG ID: {dag_id}\n")

                    # Batch fetch all job info for the DAG for efficiency
                    # job_infos = await asyncio.gather(
                    #     *[self.get_job(node_id) for node_id in sorted_node_ids]
                    # )
                    # job_info_map = {ji.id: ji for ji in job_infos if ji}
                    job_info_map = {
                        j.id: j for j in await frontier.get_jobs_by_dag_id(dag_id)
                    }

                    level_to_executors = defaultdict(set)
                    job_states = {}
                    job_executors = {}

                    for node_id in sorted_node_ids:
                        job_info = job_info_map.get(node_id)
                        node_state = "NOT_FOUND"
                        executor = _get_executor_from_work_info(job_info)

                        if job_info:
                            if job_info.state:
                                node_state = job_info.state.value
                                if job_info.state.is_terminal():
                                    completed_nodes += 1
                            if job_info.job_level is not None:
                                level_to_executors[job_info.job_level].add(executor)

                        job_states[node_id] = node_state
                        job_executors[node_id] = executor

                    debug_file.write("    Level to Executor Mapping:\n")
                    for level, executors in sorted(level_to_executors.items()):
                        debug_file.write(
                            f"      Level {level}: {', '.join(sorted(list(executors)))}\n"
                        )
                    debug_file.write("\n")

                    debug_file.write("    Nodes (topological order):\n")

                    for node_id in sorted_node_ids:
                        node = node_map.get(node_id)
                        job_info = job_info_map.get(node_id)
                        node_name = f" ({node.query_str})" if node else ""
                        executor_info = job_executors.get(node_id, "UNKNOWN")
                        level_info = job_info.job_level if job_info else "N/A"
                        node_state_str = job_states.get(node_id, "NOT_FOUND")
                        debug_file.write(
                            f"      - {node_id} {node_state_str:<10} {level_info:<3} {executor_info:<24} {node_name} \n"
                        )

                    completion_percentage = (
                        (completed_nodes / total_nodes) * 100 if total_nodes > 0 else 0
                    )
                    debug_file.write(
                        f"    Completion: {completion_percentage:.2f}% ({completed_nodes}/{total_nodes} completed)\n\n"
                    )
                except Exception as e:
                    debug_file.write(f"    Error processing DAG {dag_id}: {e}\n\n")

        logger.debug(
            f"Candidates and planned jobs written to {debug_file_path} for analysis."
        )
    except Exception as debug_error:
        logger.error(
            f"Failed to write candidates and planned jobs to debug file: {debug_error}"
        )
