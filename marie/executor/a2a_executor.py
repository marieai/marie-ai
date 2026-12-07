"""Expose Strands A2A JSON-RPC through the Marie DocList gateway."""

import json
from collections.abc import Callable
from importlib import import_module
from inspect import signature
from typing import Any, Dict, Optional

import httpx
from a2a.types import AgentCard, Part, Task, TextPart
from a2a.utils import get_text_parts, new_agent_parts_message
from docarray import DocList
from docarray.documents import TextDoc
from marie.agent.runtime import openai_model
from strands import Agent
from strands.multiagent.a2a import A2AServer

from marie.runtime import Executor, requests
from marie.serve.executors import __dry_run_endpoint__


class A2AMarieExecutor(Executor):
    """Forward Marie gateway requests to a context-isolated Strands A2A server.

    Provide agent_config with an OpenAI-compatible model ID, or supply a
    factory that returns a fresh Strands Agent for the given A2A context.
    """

    def __init__(
        self,
        agent_config: dict[str, Any] | None = None,
        a2a_config: dict[str, Any] | None = None,
        agent_factory: Callable[[str], Agent] | str | None = None,
        agent_class: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        config = dict(agent_config or {})
        options = dict(a2a_config or {})
        url = options.pop("url", "http://localhost:8000/a2a")
        self._return_completed_message = not options.pop("streaming", True)
        push_notifications = options.pop("push_notifications", False)

        if agent_factory is not None and agent_class is not None:
            raise ValueError("Specify one of agent_factory and agent_class")
        target = agent_factory if agent_factory is not None else agent_class
        if isinstance(target, str):
            module, _, name = target.rpartition(".")
            target = getattr(import_module(module), name)

        class_uses_context = (
            agent_class is not None and "context_id" in signature(target).parameters
        )

        def build_agent(context_id: str) -> Agent:
            if agent_class is not None:
                if class_uses_context:
                    return target(**{**config, "context_id": context_id})
                return target(**config)
            if target is not None:
                return target(context_id, **config)
            settings = dict(config)
            model_id = settings.pop("model")
            model = openai_model(model_id, **settings.pop("model_options", {}))
            settings.setdefault("name", "Marie Agent")
            settings.setdefault(
                "description", "Answers requests through the Marie gateway."
            )
            settings.setdefault("callback_handler", None)
            return Agent(model=model, **settings)

        self._server = A2AServer(
            agent_factory=build_agent,
            http_url=url,
            serve_at_root=True,
            version=options.pop("version", "1.0.0"),
            enable_a2a_compliant_streaming=True,
            **options,
        )
        self._server.agent_card_url = url
        self._server.capabilities.push_notifications = push_notifications
        self._rpc_transport = httpx.ASGITransport(app=self._server.to_starlette_app())

    @property
    def agent_card(self) -> AgentCard:
        """Return the SDK-generated card advertised by the gateway."""
        card = self._server.public_agent_card
        card.capabilities = card.capabilities.model_copy(update={"streaming": False})
        return card

    @requests(on=["/.well-known/agent-card.json", "/.well-known/agent.json"])
    async def agent_card_endpoint(
        self,
        docs: DocList[TextDoc],
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> DocList[TextDoc]:
        """Return the agent card for A2A discovery.

        Returns:
            DocList containing the agent card as JSON.
        """
        card_json = self.agent_card.model_dump(by_alias=True, exclude_none=True)
        return DocList[TextDoc]([TextDoc(text=json.dumps(card_json))])

    @requests(on="/a2a")
    async def a2a_endpoint(
        self,
        docs: DocList[TextDoc],
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> DocList[TextDoc]:
        """Handle A2A JSON-RPC requests.

        Accepts JSON-RPC requests in the request body (via docs[0].text)
        and returns the JSON-RPC response.

        Args:
            docs: DocList containing the JSON-RPC request.
            parameters: Additional parameters.

        Returns:
            DocList containing the JSON-RPC response.
        """

        # Extract request from first doc
        if not docs or not docs[0].text:
            error_response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": "Invalid request: empty body",
                },
            }
            return DocList[TextDoc]([TextDoc(text=json.dumps(error_response))])

        try:
            request = json.loads(docs[0].text)
        except json.JSONDecodeError as e:
            error_response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32700,
                    "message": f"Parse error: {e}",
                },
            }
            return DocList[TextDoc]([TextDoc(text=json.dumps(error_response))])

        if not isinstance(request, dict):
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": "Expected a JSON-RPC request object",
                },
            }
        elif request.get("method") in {"message/stream", "tasks/resubscribe"}:
            response = {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32004, "message": "Use the HTTP streaming endpoint"},
            }
        else:
            async with httpx.AsyncClient(
                transport=self._rpc_transport, base_url="http://a2a"
            ) as client:
                raw_response = await client.post("/", json=request)
                response = raw_response.json()
            result = response.get("result")
            if (
                self._return_completed_message
                and request.get("method") == "message/send"
                and isinstance(result, dict)
                and result.get("kind") == "task"
                and result.get("status", {}).get("state") == "completed"
            ):
                # The nonstreaming gateway contract returns a Message for completed sends.
                task = Task.model_validate(result)
                parts = [
                    part for artifact in task.artifacts or [] for part in artifact.parts
                ]
                # Plain text deltas historically form one text part, even for empty output.
                if all(
                    isinstance(part.root, TextPart) and part.root.metadata is None
                    for part in parts
                ):
                    parts = [Part(root=TextPart(text="".join(get_text_parts(parts))))]
                message = new_agent_parts_message(parts, task.context_id, task.id)
                response["result"] = message.model_dump(
                    by_alias=True, exclude_none=True
                )
        return DocList[TextDoc]([TextDoc(text=json.dumps(response))])

    @requests(on="/")
    async def default_endpoint(
        self,
        docs: DocList[TextDoc],
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> DocList[TextDoc]:
        """Default endpoint returning agent info."""
        info = {
            "name": self.agent_card.name,
            "description": self.agent_card.description,
            "version": self.agent_card.version,
            "a2a_endpoint": "/a2a",
            "agent_card_endpoint": "/.well-known/agent-card.json",
        }
        return DocList[TextDoc]([TextDoc(text=json.dumps(info))])

    @requests(on=__dry_run_endpoint__)
    async def dry_run_func(
        self,
        docs: DocList[TextDoc],
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """Dry run endpoint for health checks."""
        self.logger.debug("A2A executor dry run completed")
