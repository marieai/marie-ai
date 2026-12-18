"""Marie executor for request-scoped Strands agents.

This module provides the AgentExecutor which integrates the agent framework
with Marie's executor system, enabling agents to be deployed as services.
"""

import asyncio
import base64
import inspect
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from pkgutil import resolve_name
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

if TYPE_CHECKING:
    from marie.agent.guardrails.chain import GuardrailChain
    from strands.vended_plugins.skills import Skill

    from marie.agent.memory import Mem0Store
    from marie.executor.agent.sandbox_contracts import AttemptDeployment
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

from docarray import DocList
from docarray.documents import TextDoc
from marie.agent.guardrails.tool_hook import ToolGuardrails
from marie.agent.runtime import openai_model
from marie.engine.output_parser import parse_json_markdown
from strands import Agent
from strands.models import Model
from strands.tools.executors import SequentialToolExecutor
from strands.types.content import ContentBlock, Message
from strands.types.tools import AgentTool
from strands.vended_interventions.hitl import HumanInTheLoop

from deploy.marie_sandbox.protocol import model_name
from marie.api import AssetKeyDoc
from marie.constants import DEFAULT_DAEMON_ADDR
from marie.executor.agent.config import AgentConfig
from marie.executor.agent.conversation import (
    ConversationStore,
    Scope,
    conversation_scope,
)
from marie.executor.agent.plugin_models import (
    AgentPluginRequest,
    AgentPluginResponse,
    AgentPluginRoute,
)
from marie.executor.agent.tools.registry import (
    plugin_tool_runtime,
    resolve_executor_tools,
)
from marie.executor.marie_executor import MarieExecutor
from marie.logging_core.logger import MarieLogger
from marie.organization_paths import skill_roots
from marie.plugins.embedded import EmbeddedPlugins
from marie.runtime import requests
from marie.serve.executors import __dry_run_endpoint__

logger = MarieLogger("marie.executor.agent.agent_executor")


class AgentPluginResultDoc(TextDoc):
    """Plugin response with an optional projection for scheduler job history."""

    job_output: dict[str, Any] | None = None


class AgentResponseDoc(TextDoc):
    """Agent output and execution metadata serialized by DocArray."""

    tags: dict[str, Any]
    job_output: dict[str, Any] | None = None


class AgentExecutor(MarieExecutor):
    """Execute a Strands agent with request-scoped tools and guardrails.

    Provides HTTP/gRPC endpoints for agent interactions with support for:
    - Tool registration and management
    - Conversation state persistence
    - Streaming responses
    - DAG task spawning

    Example YAML configuration:
        ```yaml
        jtype: AgentExecutor
        with:
          backend: openai
          backend_config:
            base_url: http://localhost:8000/v1
            max_iterations: 10
          tools:
            - search
            - calculator
          system_message: "You are a helpful assistant."
        ```

    Example usage:
        ```python
        executor = AgentExecutor(
            backend="openai",
            backend_config={
                "base_url": "http://localhost:8000/v1",
            },
            tools=["search", "calculator"],
        )

        # Via endpoint
        result = await executor.chat_endpoint(
            docs=[TextDoc(text="Hello, what can you do?")],
            parameters={"conversation_id": "conv-123", "model": "qwen2_5_vl_7b"},
        )
        ```
    """

    def __init__(
        self,
        backend: str = "openai",
        backend_config: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Union[str, Dict, AgentTool]]] = None,
        system_message: Optional[str] = None,
        config_path: Optional[str] = None,
        enable_conversation_store: bool = True,
        plugins: list[dict[str, Any]] | None = None,
        agent_routes: dict[str, dict[str, Any] | AgentPluginRoute] | None = None,
        plugin_daemon_addr: str = DEFAULT_DAEMON_ADDR,
        model: Model | None = None,
        review_tool_call: Callable[[str], Awaitable[bool]] | str | None = None,
        sandbox: dict[str, Any] | None = None,
        strands_box: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        """Initialize the AgentExecutor.

        Args:
            backend: OpenAI-compatible provider for existing YAML deployments
            backend_config: OpenAI inference and execution limit settings
            sandbox: Marie Sandbox transport and scheduler database binding
            strands_box: Previous name for the sandbox setting
            model: Optional native Strands model supplied by the deployment
            review_tool_call: Async reviewer callable, or its module:function deployment path
            tools: List of tool names, configs, or instances
            system_message: System message for the agent
            config_path: Path to YAML configuration file
            enable_conversation_store: Enable conversation persistence
            plugins: Embedded application packages owned by this executor
            agent_routes: Allowlisted agent references mapped to package actions
            plugin_daemon_addr: Host-selected address for the owned plugin daemon
            **kwargs: Additional MarieExecutor arguments
        """
        if 'firecracker' in kwargs:
            raise ValueError('Use sandbox.release and select an installed workload')
        if strands_box is not None:
            if sandbox is not None:
                raise ValueError('Specify the sandbox setting once')
            sandbox = strands_box
        super().__init__(**kwargs)

        # Load config from file if provided
        config: Optional[AgentConfig] = None
        if config_path:
            config = AgentConfig.from_yaml(config_path)
            backend = config.backend
            backend_config = {
                **config.llm.model_dump(exclude_none=True, exclude={"model"}),
                "max_iterations": config.max_iterations,
            }
            if config.sandbox is not None:
                sandbox = config.sandbox
            tools = config.get_tool_list()
            system_message = config.system_message

        # Guardrail configuration is resolved after tool registration.
        self._config = config

        if backend != "openai":
            raise ValueError(
                f"Unsupported backend {backend!r}; supply a Strands model with model="
            )
        self._mem0_client = None
        self._model = model
        self._agent_catalog = None
        if isinstance(review_tool_call, str):
            if ":" not in review_tool_call:
                raise ValueError("Configure review_tool_call as module:function")
            review_tool_call = resolve_name(review_tool_call)
            if not (
                inspect.iscoroutinefunction(review_tool_call)
                or inspect.iscoroutinefunction(
                    getattr(review_tool_call, "__call__", None)
                )
            ):
                raise ValueError(
                    "Configured review_tool_call must be an async callable"
                )
        if review_tool_call is not None and not callable(review_tool_call):
            raise ValueError("Configured review_tool_call must be callable")
        self._review_tool_call = review_tool_call
        self._agent_name = config.name if config else "openai"
        self._backend_config = backend_config or {}
        unknown = set(self._backend_config) - {
            "model",
            "system_message",
            "temperature",
            "max_tokens",
            "api_key",
            "base_url",
            "timeout_seconds",
            "max_retries",
            "stream",
            "max_iterations",
        }
        if "model" in self._backend_config:
            raise ValueError(
                "Move backend_config.model to the agent definition or Studio AI Settings"
            )
        if unknown:
            raise ValueError(
                f"Unsupported executor backend_config options: {sorted(unknown)}"
            )
        self._isolated_execution = None
        self.optional_claim_endpoint = '/agent/execute' if sandbox is None else None
        if sandbox is not None:
            allowed_routes = {'/agent/execute', '/status', __dry_run_endpoint__}
            canonical = AgentExecutor.requests_by_class['AgentExecutor']
            for route in allowed_routes:
                if (
                    route not in self.requests
                    or self.requests[route].fn is not canonical[route].fn
                ):
                    raise ValueError(
                        'Marie Sandbox execution and health routes cannot be remapped'
                    )
            for route in self.requests.keys() - allowed_routes:
                del self.requests[route]
            if (
                plugins
                or agent_routes
                or tools
                or model is not None
                or review_tool_call is not None
            ):
                raise ValueError(
                    'Marie Sandbox workers cannot host a local model, tools or plugin routes'
                )
            if getattr(self, 'dynamic_batching', {}):
                raise ValueError(
                    'Marie Sandbox workers require one request per scheduler attempt and cannot batch tasks'
                )
            if config is not None:
                self._validate_isolated_config(config)
            from deploy.firecracker.profile import LOCAL_PROFILE
            from marie.executor.agent.sandbox_contracts import AttemptDeployment

            deployment = AttemptDeployment.from_config(sandbox)
            unsupported = self._backend_config.keys() - {
                'system_message',
                'max_iterations',
            }
            if (
                deployment.runtime.provider == 'self_hosted'
                and deployment.runtime.profile == LOCAL_PROFILE
            ):
                unsupported.discard('base_url')
            if unsupported:
                raise ValueError(
                    'Configure Box workload model settings in its deployment profile'
                )
            self._configure_sandbox(deployment)
        self._system_message = system_message
        self._tool_specs = tools or []

        runtime_args = kwargs.get('runtime_args') or {}
        executor_identity = (
            runtime_args.get('name', 'agent_executor')
            if isinstance(runtime_args, dict)
            else getattr(runtime_args, 'name', 'agent_executor')
        )
        self.embedded_plugins = EmbeddedPlugins(
            plugins,
            executor_identity=executor_identity,
            daemon_addr=plugin_daemon_addr,
        )
        if agent_routes is not None and not isinstance(agent_routes, dict):
            raise ValueError('agent_routes must be a mapping')
        self._agent_routes: dict[str, AgentPluginRoute] = {}
        for configured_ref, configured_route in (agent_routes or {}).items():
            agent_ref = str(configured_ref).strip()
            if not agent_ref or agent_ref in self._agent_routes:
                raise ValueError(
                    f'Invalid or duplicate agent route: {configured_ref!r}'
                )
            route = AgentPluginRoute.model_validate(configured_route)
            self.embedded_plugins.validate_action(route.package, route.action)
            self._agent_routes[agent_ref] = route
        self._preflight_plugins()

        # Initialize components
        self._tools: Dict[str, AgentTool] = {}
        self._conversation_store: Optional[ConversationStore] = None

        self._enable_conversation_store = enable_conversation_store
        if enable_conversation_store:
            self._conversation_store = ConversationStore()

        # Lazy initialization
        self._initialized = False

        # Guardrail chains (built lazily in _ensure_initialized)
        self._before_chain: Optional["GuardrailChain"] = None
        self._after_chain: Optional["GuardrailChain"] = None
        self._tool_call_chain: Optional["GuardrailChain"] = None

    @staticmethod
    def _validate_isolated_config(config: AgentConfig) -> None:
        if config.sandbox and config.llm.model is not None:
            raise ValueError(
                'Choose the sandbox agent model on the agent or in Studio AI Settings'
            )
        if (
            config.mem0.enabled
            or config.mcp.enabled
            or ('skills' in config.model_fields_set and config.skills.enabled)
            or (config.guardrails and config.guardrails.tool_call)
        ):
            raise ValueError(
                'Isolated workers cannot host local memory, MCP, skills or tool guardrails'
            )

    def _preflight_plugins(self) -> None:
        """Start the plugin daemon at boot so a misconfiguration is reported
        here rather than on the first request. Failures are logged, never raised."""
        packages = self.embedded_plugins.configured_packages
        if not packages:
            return
        try:
            self.embedded_plugins.ensure_started()
        except Exception as error:
            logger.error(
                f'agent plugins {packages} failed to start ({error}); '
                f'agent routes {sorted(self._agent_routes)} are unavailable'
            )
            return
        logger.info(f'agent plugins ready: {packages}')

    def close(self) -> None:
        self.embedded_plugins.close()
        super().close()

    async def aclose(self) -> None:
        try:
            if self._isolated_execution is not None and hasattr(
                self._isolated_execution, 'aclose'
            ):
                await self._isolated_execution.aclose()
        finally:
            await super().aclose()

    def _ensure_initialized(self) -> None:
        """Load the executor’s trusted tools and guardrail configuration."""
        if self._initialized:
            return

        if self._config:
            if self._config.mem0.enabled:
                from mem0 import AsyncMemory

                self._mem0_client = AsyncMemory.from_config(
                    self._config.mem0.model_dump(exclude={"enabled"}, exclude_none=True)
                )
            memory = self._config.memory
            if self._enable_conversation_store:
                self._conversation_store = (
                    ConversationStore(max_messages_per_conversation=memory.max_messages)
                    if memory.type == "chat_buffer"
                    else None
                )

        # Initialize tools
        if self._tool_specs:
            self._tools = resolve_executor_tools(self._tool_specs)
            logger.info(
                f"Initialized {len(self._tools)} tools: {list(self._tools.keys())}"
            )

        # Initialize guardrails from config
        if self._config and self._config.guardrails:
            from marie.agent.guardrails.chain import GuardrailChain
            from marie.agent.guardrails.registry import resolve_guardrails_for_phase

            gc = self._config.guardrails

            # Build before guardrails
            if gc.before:
                before_guards = resolve_guardrails_for_phase(
                    "before", [e.model_dump() for e in gc.before]
                )
                self._before_chain = GuardrailChain(before_guards)
                logger.info(f"Initialized {len(before_guards)} before-guardrails")

            # Build after guardrails
            if gc.after:
                after_guards = resolve_guardrails_for_phase(
                    "after", [e.model_dump() for e in gc.after]
                )
                self._after_chain = GuardrailChain(after_guards)
                logger.info(f"Initialized {len(after_guards)} after-guardrails")

            # The SDK runs tool guards before dispatch, including plugin-provided tools.
            if gc.tool_call:
                tool_guards = resolve_guardrails_for_phase(
                    "tool_call", [e.model_dump() for e in gc.tool_call]
                )
                self._tool_call_chain = GuardrailChain(tool_guards)
                logger.info(f"Initialized {len(tool_guards)} tool-call guardrails")

        self._initialized = True

    def _request_memory(self, parameters: dict[str, Any]) -> "Mem0Store | None":
        if self._mem0_client is None:
            return None
        from marie.agent.memory import Mem0Store

        tenant_id, user_id = (
            parameters.get("organization_id"),
            parameters.get("user_id"),
        )
        if not tenant_id or not user_id:
            raise ValueError("Mem0 requires organization_id and user_id")
        return Mem0Store(
            self._mem0_client,
            tenant_id=str(tenant_id),
            user_id=str(user_id),
            agent_id=self._agent_name,
            auto_store=False,
        )

    def configure_attempt_worker(self) -> None:
        """Validate sandbox setup before the worker registers with the gateway."""
        if self.optional_claim_endpoint is None or self._isolated_execution is not None:
            return
        from marie.executor.agent.sandbox_contracts import AttemptDeployment

        route = self.optional_claim_endpoint
        canonical = AgentExecutor.requests_by_class['AgentExecutor'][route]
        if route not in self.requests or self.requests[route].fn is not canonical.fn:
            raise ValueError('Scheduled agent execution cannot be remapped')
        self._configure_sandbox(
            AttemptDeployment.for_saved_agents(
                timeout_seconds=self._backend_config.get('timeout_seconds')
            )
        )

    def _configure_sandbox(self, deployment: "AttemptDeployment") -> None:
        from marie.executor.agent.sandbox_worker import AttemptWorker

        self._attempt_worker = AttemptWorker(
            deployment,
            'application',
            model_base_url=self._backend_config.get('base_url'),
        )
        self._isolated_execution = self._attempt_worker
        mode = 'shared' if self.optional_claim_endpoint else 'sandbox-only'
        self.logger.info(
            'AgentExecutor sandbox configured\n'
            f'Mode                   {mode} (/agent/execute)\n'
            f'{self._attempt_worker.startup_summary()}'
        )

    def set_agent_model_catalog(
        self, connection_pool: Callable[[], Awaitable["AsyncPostgresConnectionPool"]]
    ) -> None:
        """Use the worker's job store for requests without an admitted model selection."""
        self._agent_catalog = connection_pool

    def _request_skills(self, parameters: dict[str, Any]) -> dict[str, "Skill"]:
        if (
            not self._config
            or not self._config.skills.enabled
            or self.optional_claim_endpoint is None
        ):
            return {}
        from strands.vended_plugins.skills import Skill

        skills: dict[str, Skill] = {}
        org = parameters.get("organization_id")
        if org is not None:
            for root in skill_roots(org):
                if not root.is_dir():
                    continue
                for directory in sorted(root.iterdir()):
                    file = directory / "SKILL.md"
                    if (
                        directory.is_symlink()
                        or file.is_symlink()
                        or not file.is_file()
                    ):
                        continue
                    try:
                        skill = Skill.from_file(file)
                    except (ValueError, FileNotFoundError):
                        logger.warning("Skipping invalid skill at %s", file)
                        continue
                    skills[skill.name] = skill
            return skills

        if parameters.get("run_attempt_id") or parameters.get("run_owner"):
            return {}
        # Standalone executors can still point at an explicit local skill library.
        paths = [Path(path) for path in self._config.skills.skill_paths]
        if not paths:
            default = Path(os.environ.get("MARIE_SKILLS_PATH", "config/skills"))
            if default.is_dir():
                paths.append(default)
        for path in paths:
            if not path.is_dir():
                raise ValueError(f"Skill directory does not exist: {path}")
            loaded = (
                [Skill.from_file(path)]
                if (path / "SKILL.md").is_file()
                else Skill.from_directory(path)
            )
            skills.update((skill.name, skill) for skill in loaded)
        return skills

    async def _create_agent(
        self,
        parameters: dict[str, Any],
        history: list[Message] | None = None,
        memory_store: "Mem0Store | None" = None,
        *,
        review: Callable[[str], Awaitable[bool]] | None = None,
    ) -> Agent:
        config = self._backend_config
        payload = parameters.get('payload')
        op = payload.get('op_params') if isinstance(payload, dict) else None
        selected = parameters.get('model')
        if isinstance(op, dict):
            selected = op.get('model', selected)
        inherited = (
            isinstance(payload, dict) and payload.get('agent_model_source') == 'default'
        )
        model = self._model if selected is None or inherited else None
        if model is None:
            if (
                self._config
                and self._config.llm.model
                and (selected is None or inherited)
            ):
                selected = self._config.llm.model
            if selected is None and self._agent_catalog is not None:
                pool = await self._agent_catalog()
                if await pool.fetchval(
                    "SELECT to_regclass('marie_runtime.agent_model_default') IS NOT NULL"
                ):
                    selected = await pool.fetchval(
                        'SELECT model FROM marie_runtime.agent_model_default'
                    )
            if selected is None:
                raise ValueError(
                    "Choose a model for the agent or set the shared chat and agent model in Studio AI Settings"
                )
            params = {
                name: config[name]
                for name in ("temperature", "max_tokens")
                if config.get(name) is not None
            }
            if parameters.get("seed") is not None:
                params["seed"] = parameters["seed"]
            model = openai_model(
                model_name(selected),
                api_key=config.get("api_key"),
                base_url=config.get("base_url"),
                timeout=config.get("timeout_seconds", 300.0),
                max_retries=config.get("max_retries", 0),
                params=params,
                stream=config.get("stream", True),
            )
        system_prompt = self._system_message or config.get(
            "system_message", "You are a helpful assistant."
        )
        default_names = (
            self._config.skills.default_skills
            if self._config and self._config.skills.enabled
            else []
        )
        skills = await asyncio.to_thread(self._request_skills, parameters)
        required = list(default_names)
        if parameters.get("skill_name"):
            required.append(parameters["skill_name"])
        for name in dict.fromkeys(required):
            if name not in skills:
                raise ValueError(f"Unknown configured skill: {name}")
            system_prompt += f"\n\nSkill {name}\n{skills[name].instructions}"
        plugins = []
        if skills:
            from strands.vended_plugins.skills import AgentSkills

            available = [
                skill
                for name, skill in skills.items()
                if name not in required and self._config.skills.auto_match
            ]
            if available:
                plugins.append(AgentSkills(skills=available))
        reviewer = self._review_tool_call if review is None else review
        agent = Agent(
            model=model,
            name=self._agent_name,
            description=self._config.description if self._config else None,
            tools=list(self._tools.values()),
            messages=history,
            callback_handler=None,
            interventions=[HumanInTheLoop(ask=reviewer)]
            if reviewer is not None
            else None,
            hooks=[ToolGuardrails(self._tool_call_chain)]
            if self._tool_call_chain
            else None,
            retry_strategy=None,
            tool_executor=SequentialToolExecutor(),
            system_prompt=system_prompt,
            plugins=plugins,
            memory_manager={"stores": [memory_store], "search_tool_config": False}
            if memory_store
            else None,
        )
        return agent

    def _turn_limit(self, parameters: dict[str, Any]) -> dict[str, int]:
        return {
            "turns": parameters.get(
                "max_iterations", self._backend_config.get("max_iterations", 10)
            )
        }

    @requests(on="/agent/execute-reviewed")
    async def execute_reviewed_endpoint(
        self,
        docs: DocList[AssetKeyDoc],
        parameters: Dict[str, Any],
        **kwargs: Any,
    ) -> DocList[AgentResponseDoc]:
        """Execute the scheduled text task with the deployment's tool reviewer."""
        reviewer = self._review_tool_call
        if reviewer is None:
            raise ValueError(
                "Reviewed agent execution requires a configured review_tool_call"
            )
        task = (parameters.get("payload") or {}).get("op_params", {}).get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Reviewed agent execution requires payload.op_params.task")
        job_id = self._required_execution_id(parameters, "job_id")
        decisions = {"approved": 0, "denied": 0}

        async def review(proposal: str) -> bool:
            # A fresh ID distinguishes repeated calls with identical arguments.
            answer = await reviewer(f"Job {job_id} | Review {uuid.uuid4()}\n{proposal}")
            approved = answer is True
            decisions["approved" if approved else "denied"] += 1
            return approved

        result = await self._execute(
            DocList[TextDoc]([TextDoc(text=task)]),
            {"execution_id": job_id, "payload": parameters["payload"]},
            review=review,
        )
        for doc in result:
            doc.tags["tool_reviews"] = decisions
        return result

    @requests(on="/agent/execute")
    async def execute_endpoint(
        self,
        docs: DocList[TextDoc],
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> DocList[AgentResponseDoc]:
        """Execute one stateless agent task for a workflow node."""
        parameters = parameters or {}
        execute = self._execute_local_task
        if self._isolated_execution is not None and (
            self.optional_claim_endpoint is None or self._isolated_execution.has_claim()
        ):
            execute = self._execute_isolated_task
        payload = parameters.get('payload')
        op_params = payload.get('op_params') if isinstance(payload, dict) else None
        if not (
            parameters.get('job_id')
            and isinstance(op_params, dict)
            and 'store_response' in op_params
        ):
            return await execute(docs, parameters)

        # Job history is a host concern. The backend receives its usual task.
        task_params = op_params.copy()
        store_response = task_params.pop('store_response')
        if not isinstance(store_response, bool):
            raise ValueError('store_response must be a boolean')
        result = await execute(
            docs, {**parameters, 'payload': {**payload, 'op_params': task_params}}
        )
        if store_response and isinstance(result, DocList):
            (answer,) = result
            answer.job_output = {'text': answer.text}
        return result

    async def _execute_local_task(
        self, docs: DocList[TextDoc], parameters: dict[str, Any]
    ) -> DocList[AgentResponseDoc]:
        payload = parameters.get('payload')
        op_params = payload.get('op_params') if isinstance(payload, dict) else None
        if isinstance(payload, dict) and (
            payload.get('ref_type') == 'agent_turn'
            or 'agent_package_digest' in payload
            or (
                isinstance(op_params, dict)
                and op_params.get('workload') == 'repository-agent'
            )
        ):
            raise PermissionError('Saved agents require a claimed sandbox attempt')
        if isinstance(op_params, dict):
            if not docs and 'content_items' not in parameters and 'task' in op_params:
                task = op_params['task']
                if not isinstance(task, str) or not task.strip():
                    raise ValueError(
                        'Scheduled agent task requires a single nonempty text input'
                    )
                docs = DocList[TextDoc]([TextDoc(text=task)])
                if parameters.get('job_id') and not parameters.get('execution_id'):
                    parameters = {**parameters, 'execution_id': parameters['job_id']}
        return await self._execute(docs, parameters)

    async def _execute_isolated_task(
        self, docs: DocList[TextDoc], parameters: dict[str, Any]
    ) -> DocList[AgentResponseDoc]:
        from deploy.marie_sandbox.protocol import bounded_text
        from deploy.marie_sandbox.workload_contract import contract_for

        payload = parameters.get('payload')
        op_params = payload.get('op_params') if isinstance(payload, dict) else None
        contract = contract_for(
            op_params.get('workload', 'default')
            if isinstance(op_params, dict)
            else None
        )
        allowed_fields = {'task'}
        if isinstance(op_params, dict) and 'workload' in op_params:
            allowed_fields.add('workload')
        if isinstance(op_params, dict) and 'model' in op_params and contract.model:
            model_name(op_params['model'])
            allowed_fields.add('model')
        if contract.binding_kind == 'repository_agent' and isinstance(op_params, dict):
            allowed_fields.update(
                op_params.keys() & {'step_tool_ids', 'member_tool_ids'}
            )
        allowed_fields.update(contract.task_fields)
        if (
            docs
            or not isinstance(op_params, dict)
            or set(op_params) != allowed_fields
            or any(
                key in parameters
                for key in (
                    'content_items',
                    'output_schema',
                    'structured_output_retries',
                    'skill_name',
                    'max_iterations',
                    'timeout_seconds',
                    'seed',
                )
            )
        ):
            raise ValueError(
                'Isolated execution requires the configured scheduled task capability'
            )
        submitted_task = bounded_text(op_params['task'])
        docs = DocList[TextDoc]([TextDoc(text=submitted_task)])
        self._ensure_initialized()
        execution_id = self._required_execution_id(parameters, 'job_id')
        prompt, before, blocked = await self._run_before_guardrails(
            docs, execution_id, parameters
        )
        if blocked is not None:
            return blocked
        started = time.monotonic()
        answer = await self._isolated_execution.execute(
            '\n'.join(block['text'] for block in prompt),
            self._system_message
            or self._backend_config.get(
                'system_message', 'You are a helpful assistant.'
            ),
            parameters,
            submitted_task=submitted_task,
        )
        if contract.run_review and 'job_suspension' in answer:
            return answer
        output = answer['job_output'] if contract.run_review else None
        if output is not None:
            answer = output['text']
        details = {'workload': op_params.get('workload', 'default')}
        guardrail_context = details
        answer, after, status = await self._run_after_guardrails(
            answer, execution_id, parameters, guardrail_context
        )
        if output is not None:
            return {'job_output': {**output, 'text': answer}}
        return DocList[AgentResponseDoc](
            [
                AgentResponseDoc(
                    text=answer,
                    tags={
                        'execution_id': execution_id,
                        'status': status or 'completed',
                        **details,
                        'duration_ms': (time.monotonic() - started) * 1000,
                        'guardrails': {'before': before, 'after': after},
                    },
                )
            ]
        )

    async def _execute(
        self,
        docs: DocList[TextDoc],
        parameters: dict[str, Any],
        *,
        review: Callable[[str], Awaitable[bool]] | None = None,
    ) -> DocList[AgentResponseDoc]:
        self._ensure_initialized()
        execution_id = str(parameters.get("execution_id") or uuid.uuid4())

        prompt, before_results, early_return = await self._run_before_guardrails(
            docs,
            execution_id,
            parameters,
        )
        if early_return is not None:
            return early_return

        user_turn = {"role": "user", "content": list(prompt)}
        output_schema = parameters.get("output_schema")
        if output_schema is not None:
            if not isinstance(output_schema, dict):
                raise ValueError("output_schema must be an object")
            prompt.append(
                {
                    "text": "Return the final answer as one JSON object matching this JSON "
                    f"Schema. Do not include commentary.\n{json.dumps(output_schema)}"
                }
            )

        retries = int(parameters.get("structured_output_retries", 1))
        if not 0 <= retries <= 3:
            raise ValueError("structured_output_retries must be between 0 and 3")
        timeout_seconds = float(
            parameters.get(
                "timeout_seconds", self._backend_config.get("timeout_seconds", 300.0)
            )
        )
        start_time = time.time()
        memory = self._request_memory(parameters)
        agent = await self._create_agent(parameters, memory_store=memory, review=review)
        for attempt in range(retries + 1):
            with plugin_tool_runtime(parameters):
                try:
                    async with asyncio.timeout(timeout_seconds):
                        result = await agent.invoke_async(
                            prompt, limits=self._turn_limit(parameters)
                        )
                except TimeoutError as error:
                    raise TimeoutError(
                        f"Agent execution timed out after {timeout_seconds}s"
                    ) from error

            if result.stop_reason not in {"end_turn", "stop_sequence"}:
                raise RuntimeError(f"Agent stopped with {result.stop_reason}")
            iterations = result.metrics.cycle_count
            tool_calls = sum(
                metric.call_count for metric in result.metrics.tool_metrics.values()
            )
            (
                response_text,
                after_results,
                guard_status,
            ) = await self._run_after_guardrails(
                str(result).removesuffix("\n"),
                execution_id,
                parameters,
                extra_ctx={"iterations": iterations, "tool_calls_count": tool_calls},
            )
            if guard_status or output_schema is None:
                break
            from jsonschema import Draft202012Validator

            try:
                payload = parse_json_markdown(response_text)
                if not isinstance(payload, dict):
                    raise ValueError("Agent structured output must be an object")
                Draft202012Validator(output_schema).validate(payload)
            except Exception as error:
                if attempt == retries:
                    raise
                # Only the guarded answer may be fed back on the correction turn.
                agent.messages[-1] = {
                    "role": "assistant",
                    "content": [{"text": response_text}],
                }
                prompt = [
                    {
                        "text": "The previous final answer did not satisfy the "
                        f"required JSON object schema: {error}. Return a corrected JSON object only."
                    }
                ]
                continue
            response_text = json.dumps(payload, separators=(",", ":"))
            break

        if memory and not guard_status:
            await memory.add_messages(
                [user_turn, {"role": "assistant", "content": [{"text": response_text}]}]
            )

        return DocList[AgentResponseDoc](
            [
                AgentResponseDoc(
                    text=response_text,
                    tags={
                        "execution_id": execution_id,
                        "status": guard_status or "completed",
                        "iterations": iterations,
                        "structured_output_attempts": attempt + 1,
                        "duration_ms": (time.time() - start_time) * 1000,
                        "tool_calls": tool_calls,
                        "guardrails": {
                            "before": before_results,
                            "after": after_results,
                        },
                    },
                )
            ]
        )

    @requests(on='/agent/run')
    async def agent_run_endpoint(
        self,
        docs: DocList[AssetKeyDoc],
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> DocList[AgentPluginResultDoc]:
        """Run one deployment-allowlisted agent application action."""
        parameters = parameters or {}
        request = self._agent_plugin_request(parameters)
        route = self._agent_routes.get(request.agent_ref)
        if route is None:
            raise ValueError(f'Agent route is not configured: {request.agent_ref}')

        if route.model_profile is not None:
            if (
                request.model_profile is not None
                and request.model_profile != route.model_profile.name
            ):
                raise ValueError(
                    f'Model profile is not allowed for {request.agent_ref}: '
                    f'{request.model_profile!r}'
                )
        elif request.model_profile is not None:
            raise ValueError(
                f'Agent route does not accept a model profile: {request.agent_ref}'
            )

        job_id = self._required_execution_id(parameters, 'job_id')
        dag_id = self._required_execution_id(parameters, 'dag_id')
        task_id = self._required_execution_id(parameters, 'node_task_id')
        run_attempt_id = self._required_execution_id(parameters, 'run_attempt_id')
        if task_id != job_id:
            raise ValueError('Agent node_task_id must match job_id')

        payload: dict[str, Any] = {
            'agent_ref': request.agent_ref,
            'input': request.input,
            'artifacts': request.artifacts,
            'idempotency_key': request.idempotency_key,
        }
        if route.model_profile is not None:
            payload['model_profile'] = route.model_profile.model_dump(mode='json')
        if route.requires_workspace:
            workspace_root = await asyncio.to_thread(
                self._resolve_agent_workspace,
                docs,
                parameters,
            )
            payload['workspace'] = {
                'root': workspace_root,
                'access': 'read_only',
            }

        invocation = await self.embedded_plugins.invoke_async(
            route.package,
            route.action,
            payload,
            execution_metadata={
                'dag_id': dag_id,
                'task_id': task_id,
                'attempt': run_attempt_id,
                'job_id': job_id,
            },
            request_id=job_id,
        )
        response = AgentPluginResponse(
            agent_ref=request.agent_ref,
            result=invocation.result,
            frames=list(invocation.frames),
            request_id=invocation.request_id,
            trace_id=invocation.trace_id,
        )
        return DocList[AgentPluginResultDoc](
            [
                AgentPluginResultDoc(
                    job_output=invocation.result.get("job_output"),
                    text=response.model_dump_json(),
                )
            ]
        )

    @staticmethod
    def _agent_plugin_request(parameters: Dict[str, Any]) -> AgentPluginRequest:
        payload = parameters.get('payload')
        op_params = payload.get('op_params') if isinstance(payload, dict) else None
        if isinstance(op_params, dict):
            return AgentPluginRequest.model_validate(op_params)

        infrastructure_fields = {
            'dag_id',
            'job_id',
            'node_task_id',
            'partition_key',
            'payload',
            'queue_id',
            'ref_id',
            'ref_type',
            'run_attempt_id',
            'run_owner',
        }
        request_data = {
            key: value
            for key, value in parameters.items()
            if key not in infrastructure_fields
        }
        return AgentPluginRequest.model_validate(request_data)

    @staticmethod
    def _required_execution_id(parameters: Dict[str, Any], key: str) -> str:
        value = parameters.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Agent execution requires {key}')
        return value.strip()

    def _resolve_agent_workspace(
        self,
        docs: DocList[AssetKeyDoc],
        parameters: Dict[str, Any],
    ) -> str:
        if len(docs) != 1:
            raise ValueError('Workspace-backed agent execution requires one document')
        asset_key = getattr(docs[0], 'asset_key', None)
        if not asset_key:
            raise ValueError('Workspace-backed agent execution requires an asset key')

        ref_id = self._required_execution_id(parameters, 'ref_id')
        ref_type = self._required_execution_id(parameters, 'ref_type')

        from marie.utils.asset_util import prepare_asset_directory
        from marie.utils.docs import docs_from_asset, frames_from_docs

        asset_docs, local_path = docs_from_asset(
            asset_key,
            getattr(docs[0], 'pages', None),
            return_file_path=True,
        )
        frames = frames_from_docs(asset_docs)
        workspace_root, _, _ = prepare_asset_directory(
            frames=frames,
            local_path=local_path,
            ref_id=ref_id,
            ref_type=ref_type,
            logger=self.logger,
            restore_dirs=['agent-output', 'parsed-result', 'work'],
        )
        return str(Path(workspace_root).resolve())

    @requests(on="/chat")
    async def chat_endpoint(
        self,
        docs: DocList[TextDoc],
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> DocList[AgentResponseDoc]:
        """Run one chat turn and retain the guarded response."""
        return await self._chat(docs, parameters or {}, streamed=False)

    @requests(on="/chat/stream")
    async def chat_stream_endpoint(
        self,
        docs: DocList[TextDoc],
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> DocList[AgentResponseDoc]:
        """Consume a native Strands event stream over the DocArray response transport."""
        return await self._chat(docs, parameters or {}, streamed=True)

    async def _chat(
        self, docs: DocList[TextDoc], parameters: dict[str, Any], *, streamed: bool
    ) -> DocList[AgentResponseDoc]:
        self._ensure_initialized()
        conversation_id = parameters.get("conversation_id") or str(uuid.uuid4())
        scope = conversation_scope(parameters)
        if self._conversation_store:
            async with self._conversation_store.turn(conversation_id, scope):
                return await self._chat_turn(
                    docs, parameters, conversation_id, scope, streamed=streamed
                )
        return await self._chat_turn(
            docs, parameters, conversation_id, scope, streamed=streamed
        )

    async def _chat_turn(
        self,
        docs: DocList[TextDoc],
        parameters: dict[str, Any],
        conversation_id: str,
        scope: Scope,
        *,
        streamed: bool,
    ) -> DocList[AgentResponseDoc]:
        prompt, before_results, early_return = await self._run_before_guardrails(
            docs, conversation_id, parameters
        )
        if early_return is not None:
            return early_return
        history = (
            await self._conversation_store.get_messages(conversation_id, scope=scope)
            if self._conversation_store
            else []
        )
        memory = self._request_memory(parameters)
        agent = await self._create_agent(parameters, history, memory)
        start_time = time.monotonic()
        tags = {"conversation_id": conversation_id}
        if streamed:
            tags["streamed"] = True
        timeout = parameters.get(
            "timeout_seconds", self._backend_config.get("timeout_seconds", 300.0)
        )
        try:
            with plugin_tool_runtime(parameters):
                async with asyncio.timeout(float(timeout)):
                    if streamed:
                        result = None
                        async for event in agent.stream_async(
                            prompt, limits=self._turn_limit(parameters)
                        ):
                            if "result" in event:
                                result = event["result"]
                        if result is None:
                            raise RuntimeError("Strands stream ended without a result")
                    else:
                        result = await agent.invoke_async(
                            prompt, limits=self._turn_limit(parameters)
                        )
        except Exception as error:
            reason = (
                f"Agent execution timed out after {timeout}s"
                if isinstance(error, TimeoutError)
                else str(error)
            )
            tags.update(
                status="failed",
                error=reason,
                duration_ms=(time.monotonic() - start_time) * 1000,
            )
            return DocList[AgentResponseDoc]([AgentResponseDoc(text="", tags=tags)])

        status = (
            "completed"
            if result.stop_reason in {"end_turn", "stop_sequence"}
            else ("cancelled" if result.stop_reason == "cancelled" else "failed")
        )
        iterations = result.metrics.cycle_count
        tool_calls = sum(
            metric.call_count for metric in result.metrics.tool_metrics.values()
        )
        response_text, after_results, guard_status = await self._run_after_guardrails(
            str(result).removesuffix("\n"),
            conversation_id,
            parameters,
            extra_ctx={"iterations": iterations, "tool_calls_count": tool_calls},
        )
        if guard_status:
            status = guard_status
        elif status == "completed":
            turn = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": [{"text": response_text}]},
            ]
            if self._conversation_store:
                await self._conversation_store.add_messages(
                    conversation_id, turn, scope=scope
                )
            if memory:
                await memory.add_messages(turn)
        else:
            tags["error"] = f"Agent stopped with {result.stop_reason}"
        tags.update(
            status=status,
            iterations=iterations,
            tool_calls=tool_calls,
            duration_ms=(time.monotonic() - start_time) * 1000,
            guardrails={"before": before_results, "after": after_results},
        )
        return DocList[AgentResponseDoc](
            [AgentResponseDoc(text=response_text, tags=tags)]
        )

    @requests(on="/tools", request_schema=DocList[TextDoc])
    async def list_tools_endpoint(
        self,
        docs: Optional[DocList[TextDoc]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> DocList[TextDoc]:
        """List available tools.

        Returns:
            DocList containing tool information as JSON
        """
        self._ensure_initialized()

        tools_info = []
        for tool in self._tools.values():
            spec = tool.tool_spec
            tools_info.append(
                {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["inputSchema"]["json"],
                }
            )

        return DocList[TextDoc]([TextDoc(text=json.dumps(tools_info, indent=2))])

    @requests(on="/conversations", request_schema=DocList[TextDoc])
    async def list_conversations_endpoint(
        self,
        docs: Optional[DocList[TextDoc]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> DocList[TextDoc]:
        """List active conversations.

        Returns:
            DocList containing conversation IDs
        """
        import json

        if not self._conversation_store:
            return DocList[TextDoc]([TextDoc(text="[]")])

        conversations = await self._conversation_store.list_conversations(
            scope=conversation_scope(parameters or {})
        )
        return DocList[TextDoc]([TextDoc(text=json.dumps(conversations, indent=2))])

    @requests(on="/conversation/clear", request_schema=DocList[TextDoc])
    async def clear_conversation_endpoint(
        self,
        docs: Optional[DocList[TextDoc]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> DocList[TextDoc]:
        """Clear a conversation.

        Args:
            parameters: Must include 'conversation_id'

        Returns:
            Confirmation message
        """
        parameters = parameters or {}
        conversation_id = parameters.get("conversation_id")

        if not conversation_id:
            return DocList[TextDoc](
                [TextDoc(text="Error: conversation_id is required")]
            )

        if self._conversation_store:
            await self._conversation_store.clear(
                conversation_id, scope=conversation_scope(parameters)
            )

        return DocList[TextDoc](
            [TextDoc(text=f"Conversation {conversation_id} cleared")]
        )

    @staticmethod
    def _user_content(
        docs: DocList[TextDoc], parameters: dict[str, Any]
    ) -> list[ContentBlock]:
        text = "\n".join(doc.text for doc in docs if doc.text)
        content = [{"text": text}] if text else []
        items = parameters.get("content_items", [])
        if not isinstance(items, list):
            raise ValueError("content_items must be an array")
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each content item must be a text or image object")
            if set(item) == {"text"} and isinstance(item["text"], str):
                content.append({"text": item["text"]})
                continue
            image = item.get("image")
            if (
                set(item) != {"image"}
                or not isinstance(image, str)
                or not image.startswith("data:image/")
            ):
                raise ValueError(
                    "Supply text or a base64 image data URI in content_items"
                )
            header, separator, data = image.partition(",")
            if not separator or not header.endswith(";base64"):
                raise ValueError("Invalid base64 image data URI")
            image_format = header[len("data:image/") : -len(";base64")]
            if image_format not in {"png", "jpeg", "gif", "webp"}:
                raise ValueError(f"Unsupported image format: {image_format}")
            content.append(
                {
                    "image": {
                        "format": image_format,
                        "source": {"bytes": base64.b64decode(data, validate=True)},
                    }
                }
            )
        return content

    async def _run_before_guardrails(
        self,
        docs: DocList[TextDoc],
        conversation_id: str,
        parameters: Dict[str, Any],
    ) -> tuple[
        list[ContentBlock], List[Dict[str, Any]], Optional[DocList[AgentResponseDoc]]
    ]:
        """Run before-guardrails on input docs.

        Args:
            docs: Input documents
            conversation_id: Conversation identifier
            parameters: Request parameters

        Returns:
            Guarded input blocks, guardrail results, and an optional early response.
            If early_return is not None, the caller should return it immediately.
        """
        from marie.agent.guardrails.result import GuardrailAction

        content = self._user_content(docs, parameters)
        results: List[Dict[str, Any]] = []

        if not self._before_chain or self._before_chain.is_empty:
            return content, results, None

        # Guard every text block before model invocation or persistence.
        user_text = "\n".join(block["text"] for block in content if "text" in block)

        ctx = {
            "phase": "before",
            "agent_name": self._agent_name,
            "conversation_id": conversation_id,
            "user_id": parameters.get("user_id"),
        }

        chain_result = await self._before_chain.run(user_text, ctx)
        results = [
            {"name": r.guardrail_name, "action": r.action.value, "score": r.score}
            for r in chain_result.results
        ]

        if chain_result.action == GuardrailAction.BLOCK:
            blocked = chain_result.results[-1] if chain_result.results else None
            return (
                content,
                results,
                DocList[AgentResponseDoc](
                    [
                        AgentResponseDoc(
                            text=(
                                blocked.message
                                if blocked
                                else "Request blocked by safety policy."
                            ),
                            tags={
                                "conversation_id": conversation_id,
                                "status": "blocked",
                                "guardrail": (
                                    blocked.guardrail_name if blocked else "unknown"
                                ),
                            },
                        )
                    ]
                ),
            )

        if chain_result.action == GuardrailAction.ESCALATE:
            escalated = chain_result.results[-1] if chain_result.results else None
            return (
                content,
                results,
                DocList[AgentResponseDoc](
                    [
                        AgentResponseDoc(
                            text="This request requires human review.",
                            tags={
                                "conversation_id": conversation_id,
                                "status": "escalated",
                                "guardrail": (
                                    escalated.guardrail_name if escalated else "unknown"
                                ),
                            },
                        )
                    ]
                ),
            )

        # MODIFY: rebuild docs with sanitized content
        if chain_result.final_content != user_text:
            content = [
                {"text": chain_result.final_content},
                *(block for block in content if "text" not in block),
            ]

        return content, results, None

    async def _run_after_guardrails(
        self,
        response_text: str,
        conversation_id: str,
        parameters: Dict[str, Any],
        extra_ctx: Optional[Dict[str, Any]] = None,
    ) -> tuple[str, List[Dict[str, Any]], str | None]:
        """Run after-guardrails on response text.

        Args:
            response_text: Agent response text
            conversation_id: Conversation identifier
            parameters: Request parameters
            extra_ctx: Additional context (iterations, tool_calls_count, etc.)

        Returns:
            Guarded response, evaluation summaries, and optional terminal status.
        """
        from marie.agent.guardrails.result import GuardrailAction

        results: List[Dict[str, Any]] = []

        if not self._after_chain or self._after_chain.is_empty:
            return response_text, results, None

        ctx = {
            "phase": "after",
            "agent_name": self._agent_name,
            "conversation_id": conversation_id,
            "user_id": parameters.get("user_id"),
        }
        if extra_ctx:
            ctx.update(extra_ctx)

        chain_result = await self._after_chain.run(response_text, ctx)
        results = [
            {"name": r.guardrail_name, "action": r.action.value, "score": r.score}
            for r in chain_result.results
        ]

        if chain_result.action == GuardrailAction.BLOCK:
            blocked = chain_result.results[-1] if chain_result.results else None
            logger.warning(
                "After-guardrail blocked: guardrail=%s score=%.2f",
                blocked.guardrail_name if blocked else "unknown",
                blocked.score if blocked else 0.0,
            )
            return "I'm unable to provide that response.", results, "blocked"

        if chain_result.action == GuardrailAction.ESCALATE:
            return "This response requires human review.", results, "escalated"

        return chain_result.final_content, results, None

    def add_tool(self, tool: Union[str, Dict, AgentTool]) -> None:
        """Add a tool to the executor.

        Args:
            tool: Tool name, config, or instance
        """
        self._ensure_initialized()
        resolved = resolve_executor_tools([tool])

        self._tools.update(resolved)

    def remove_tool(self, name: str) -> bool:
        """Remove a tool by name.

        Args:
            name: Tool name

        Returns:
            True if removed, False if not found
        """
        self._ensure_initialized()
        if name in self._tools:
            del self._tools[name]
            return True
        return False

    @classmethod
    def from_config(cls, config: AgentConfig, **kwargs: Any) -> "AgentExecutor":
        """Create an AgentExecutor from configuration.

        Args:
            config: AgentConfig instance
            **kwargs: Additional arguments

        Returns:
            Configured AgentExecutor
        """
        if config.sandbox is not None:
            cls._validate_isolated_config(config)
        instance = cls(
            backend=config.backend,
            sandbox=config.sandbox,
            backend_config={
                **config.llm.model_dump(exclude_none=True, exclude={"model"}),
                "max_iterations": config.max_iterations,
            },
            tools=config.get_tool_list(),
            system_message=config.system_message,
            **kwargs,
        )
        # Keep host configuration for lazy initialization on the first request.
        instance._agent_name = config.name
        instance._config = config
        return instance
