import logging
import os
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from io import StringIO
from typing import Any, Dict, Optional

from marie.query_planner.guardrail import GuardrailQueryDefinition
from marie.query_planner.hitl import HITL_DEFINITIONS, hitl_route
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field

from marie.constants import __default_extract_dir__
from marie.organization_paths import layout_directory
from marie.query_planner.base import Query

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class LayoutConfig:
    """
    Data class for storing layout executor configurations.
    """

    model_executors: Dict[str, str]
    serverless_executor: Optional[str] = field(default=None)


class BaseOperator(BaseModel):
    """
    Base schema for an operator object.
    """

    # this values will overwrtie the parameters in the work item meta
    name: str
    on: str = Field(..., description="Specifies which executor handles this operator.")
    name: str = Field(..., description="The name of the operator.")
    # this parameter dict will be passed in directly without modification
    op_params: Dict[str, Any] = Field(
        default_factory=dict, description="The parameters of the operator."
    )


class ExtractorOperatorConfig(BaseOperator):
    """
    Operator structure for EXTRACTOR tasks.
    """

    pass


class ComputeOperatorConfig(BaseOperator):
    """
    Operator structure for COMPUTE tasks.
    """

    pass


class MergerOperatorConfig(BaseOperator):
    """
    Operator structure for MERGER tasks.
    """

    pass


class BranchOperatorConfig(BaseOperator):
    """
    Operator structure for BRANCH tasks.
    """

    pass


class SwitchOperatorConfig(BaseOperator):
    """
    Operator structure for SWITCH tasks.
    """

    pass


class GuardrailOperatorConfig(BaseOperator):
    """
    Operator structure for GUARDRAIL tasks.
    Quality validation node that evaluates outputs against metrics.
    """

    pass


def has_mapper_config(base_dir: str, layout_name: str) -> bool:
    """
    Check if the mapper configuration file exists for a given layout.

    :param base_dir: The base directory where the configuration files are located.
    :param layout_name: The identifier for the layout configuration.
    :return: True if the configuration file exists, False otherwise.
    """
    layout_cfg_path = os.path.join(
        base_dir, layout_directory(layout_name), "mapper.yml"
    )
    return os.path.exists(layout_cfg_path)


@lru_cache(maxsize=128)
def _mapper_templates(
    base: tuple[str, str], layout: tuple[str, str] | None
) -> tuple[DictConfig, DictConfig | None]:
    def load(source: tuple[str, str]) -> DictConfig:
        name, content = source
        stream = StringIO(content)
        stream.name = name  # Preserve the source path in YAML parse errors.
        return OmegaConf.load(stream)

    config = load(base)
    if layout is not None:
        override = load(layout)
        # A mapping override can eagerly resolve a base interpolation during merge.
        if any(
            "${" in OmegaConf.to_yaml(cfg, resolve=False) for cfg in (config, override)
        ):
            return config, override
        config = OmegaConf.merge(config, override)
    return config, None


def get_mapper_config(base_dir: str, layout_name: str) -> DictConfig:
    """
    Generate a configuration dictionary by merging a base configuration file
    with a layout-specific file. If the layout-specific file doesn't exist,
    falls back to using only the base configuration.

    :param base_dir: The base directory where the configuration files are located.
    :param layout_name: The identifier for the layout configuration.
    :return: A read-only merged configuration as a DictConfig.
    """
    base_cfg_path = os.path.join(base_dir, "base", "mapper.yml")
    layout_cfg_path = os.path.join(
        base_dir, layout_directory(layout_name), "mapper.yml"
    )

    try:
        with open(base_cfg_path, encoding="utf-8") as file:
            base_source = (os.path.abspath(base_cfg_path), file.read())
    except (FileNotFoundError, NotADirectoryError) as error:
        raise FileNotFoundError(
            f"Base mapper configuration not found: {base_cfg_path}. "
            "Ensure the base configuration file exists."
        ) from error

    try:
        with open(layout_cfg_path, encoding="utf-8") as file:
            layout_source = (os.path.abspath(layout_cfg_path), file.read())
    except (FileNotFoundError, NotADirectoryError):
        logger.debug(
            "No mapper override at %s. Using base configuration.", layout_cfg_path
        )
        layout_source = None

    # Keep resolver state and explicit caller mutations local to this config.
    base, override = _mapper_templates(base_source, layout_source)
    config = (
        deepcopy(base)
        if override is None
        else OmegaConf.merge(base, deepcopy(override))
    )
    OmegaConf.set_readonly(config, True)
    return config


class JobMetadata(BaseModel):
    """
    Schema encapsulating job metadata.
    API KEY will be populated during request creation.
    """

    name: str
    action: str = "submit"
    api_key: str = "api_key_000001"
    command: str = "job"
    metadata: BaseOperator
    action_type: str = "command"

    @classmethod
    def from_task(cls, task: Query, layout: str, *, extract_dir: str | None = None):
        """
        Construct a JobMetadata instance from a given Query task object.

        :param task: The Query task instance.
        :param layout: Designates which layout configuration to apply.
        :return: A populated JobMetadata object.
        """
        logger.debug(
            f"Processing task: {task}",
        )

        # Handle both string and enum types for node_type
        task_type = task.node_type
        if hasattr(task_type, 'value'):
            # It's an enum, get the string value
            task_type = task_type.value
        task_type = str(task_type).upper()

        task_definition = task.definition
        method = task_definition.method if task_definition.method else "NOOP"
        endpoint = (
            task_definition.endpoint if task_definition.endpoint else "noop://noop"
        )
        params = task_definition.params if task_definition.params else {}

        if not endpoint:
            raise ValueError("Endpoint is not defined in the task.")
        if not task_type:
            raise ValueError("Node type is not defined in the task.")

        extract_dir = extract_dir or __default_extract_dir__
        logger.debug(f"Task Type: {task_type}, Method: {method}, Params: {params}")

        has_executor = "://" in endpoint

        if method == "EXECUTOR_ENDPOINT":
            executor_endpoint = endpoint
        elif method == "AGENT":
            executor_endpoint = "agent_executor://agent/execute"
            params = dict(params)
            if task_definition.task_description:
                params['task'] = task_definition.task_description
            if task_definition.agent_id:
                params['agent_id'] = task_definition.agent_id
            if 'member_tool_ids' in params:
                raise ValueError('Set member_tool_ids on the agent step definition')
            if task_definition.member_tool_ids:
                params['member_tool_ids'] = task_definition.member_tool_ids
            if 'step_tool_ids' in params:
                raise ValueError('Set step_tool_ids on the agent step definition')
            if task_definition.step_tool_ids:
                params['step_tool_ids'] = task_definition.step_tool_ids
            if not isinstance(params.get('task'), str) or not params['task'].strip():
                raise ValueError('An agent node requires a task description')
        elif method == "PYTHON_FUNCTION":
            if has_executor:
                executor_endpoint = (
                    endpoint  # Use original endpoint if it has an executor
                )
            else:
                serverless_exec = (
                    get_mapper_config(extract_dir, layout).serverless_executor
                    or "default"
                )
                endpoint_path = endpoint.lstrip('/')
                executor_endpoint = f"{serverless_exec}://{endpoint_path}"
        elif method == "LLM":
            model_name = getattr(task_definition, "model_name", None)
            if not model_name:
                raise ValueError("model_name is required for an LLM method.")
            if has_executor:
                executor_endpoint = endpoint  # Use the original endpoint as-is
            else:
                layout_conf = get_mapper_config(extract_dir, layout)
                executor = layout_conf.model_executors.get(model_name)
                if not executor:
                    available = (
                        list(layout_conf.model_executors.keys())
                        if layout_conf.model_executors
                        else []
                    )
                    raise ValueError(
                        f"Executor not found for model '{model_name}' in layout '{layout}'.\n"
                        f"  Available model executors: {available}\n"
                        f"  Task: {task.task_id} ({task.query_str})\n"
                        f"  Config directory: {extract_dir}\n"
                        f"  To fix: Add '{model_name}' to 'model_executors' in your mapper config, e.g.:\n"
                        f"    model_executors:\n"
                        f"      {model_name}: exec_annotator_{model_name}_default"
                    )
                endpoint_path = endpoint.lstrip('/')
                executor_endpoint = f"{executor}://{endpoint_path}"
            params['model_name'] = model_name
        elif method == "NOOP":
            executor_endpoint = "noop://noop"
        elif method == "BRANCH":
            # BRANCH nodes are control flow nodes that don't execute on an executor
            # They evaluate conditions and mark paths as active or skipped
            executor_endpoint = "branch://control"
        elif method == "SWITCH":
            # SWITCH nodes are control flow nodes for value-based routing
            executor_endpoint = "switch://control"
        elif method == "MERGER_ENHANCED":
            # Enhanced merger that handles skipped branches
            executor_endpoint = endpoint if has_executor else "merger://control"
        elif method in HITL_DEFINITIONS:
            if not isinstance(task_definition, HITL_DEFINITIONS[method]):
                raise ValueError(f"{method} requires its typed definition")
            executor_endpoint = hitl_route(method)
            if endpoint.lstrip("/") not in (
                executor_endpoint,
                executor_endpoint.split("://")[1],
            ):
                raise ValueError(f"{method} requires endpoint {executor_endpoint}")
            task_definition.validate_params()
            params = {"hitl": task_definition.model_dump(mode="json")}
        elif method == "GUARDRAIL":
            if not isinstance(task_definition, GuardrailQueryDefinition):
                raise ValueError("GUARDRAIL method requires GuardrailQueryDefinition")
            if has_executor:
                executor_name, endpoint_path = endpoint.split("://", 1)
                if executor_name != "guardrail_executor":
                    raise ValueError(
                        "GUARDRAIL nodes must execute on guardrail_executor"
                    )
                executor_endpoint = f"guardrail_executor://{endpoint_path.lstrip('/')}"
            else:
                executor_endpoint = f"guardrail_executor://{endpoint.lstrip('/')}"
            params = {
                **params,
                "guardrail": task_definition.execution_spec(
                    task.dependencies
                ).model_dump(mode="json"),
            }
        else:
            raise ValueError(f"Unsupported method type: {method}")

        # Determine which operator class to create
        operator_class = JobMetadataFactory.get_metadata_class(task_type)
        operator_instance = operator_class(
            on=executor_endpoint, name=task.query_str, op_params=params
        )

        return cls(
            name=task_type,
            metadata=operator_instance,
        )


class JobMetadataFactory:
    """
    Factory class to generate different job metadata models based on
    the node type.
    """

    @staticmethod
    def get_metadata_class(node_type: str):
        """
        Retrieve the Pydantic model class corresponding to a node type.

        :param node_type: The node type, e.g., "EXTRACTOR", "COMPUTE", "MERGER", "BRANCH", "SWITCH".
        :return: The corresponding class derived from BaseOperator.
        """
        type_mapping = {
            "EXTRACTOR": ExtractorOperatorConfig,
            "COMPUTE": ComputeOperatorConfig,
            "MERGER": MergerOperatorConfig,
            "BRANCH": BranchOperatorConfig,
            "SWITCH": SwitchOperatorConfig,
            "GUARDRAIL": GuardrailOperatorConfig,
        }
        return type_mapping.get(node_type, BaseOperator)


if __name__ == "__main__":
    task_fragment_extractor = {
        "task_id": "067adccc-8316-74a1-8000-202ea146a07b",
        "node_type": "EXTRACTOR",
        "query_str": "19: DOC VALUE EXTRACT",
        "definition": {
            "method": "LLM",
            "params": {"layout": "12345", "extractor": "doc"},
            "endpoint": "extract_field_doc",
            "model_name": "qwen_v2_5_vl",
        },
        "dependencies": ["067adccc-8316-74a1-8000-202ea146a07a"],
    }

    task_fragment_compute = {
        "task_id": "067add2f-8c54-705b-8000-625dcea3d44b",
        "node_type": "COMPUTE",
        "query_str": "18: SEGMENT extracted data",
        "definition": {
            "method": "EXECUTOR_ENDPOINT",
            "params": {"layout": "12345", "function": "segment_data"},
            "endpoint": "extract_executor://segmenter",
        },
        "dependencies": ["067add2f-8c54-705b-8000-625dcea3d44a"],
    }

    task_fragment_merger = {
        "task_id": "067abd09-7e58-7d86-8000-d592660e67d0",
        "node_type": "MERGER",
        "query_str": "30: MERGE RESULTS",
        "definition": {
            "method": "NOOP",
            "params": {"layout": "merge_789", "strategy": "sequential"},
        },
        "dependencies": ["067abd09-7e58-7d86-8000-d592660e67c0"],
    }

    layout = "12345"

    q1 = Query(**task_fragment_extractor)
    print(q1.model_dump())

    extractor_metadata = JobMetadata.from_task(Query(**task_fragment_extractor), layout)
    if False:
        extractor_metadata = JobMetadata.from_task(task_fragment_extractor, layout)
        compute_metadata = JobMetadata.from_task(task_fragment_compute, layout)

        print("\nExtractor Metadata:")
        print(extractor_metadata.model_dump_json(indent=4))

        print("\nCompute Metadata:")
        print(compute_metadata.model_dump_json(indent=4))
