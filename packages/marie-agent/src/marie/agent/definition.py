"""Declarative single agents for Marie Studio and the package runtime."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from marie.agent.runtime import openai_model
from strands import Agent
from strands.types.content import Message

if TYPE_CHECKING:
    from marie.agent.repository_tools import RepositoryHooks
    from marie.agent.turn_session import TurnSession


@dataclass(frozen=True)
class ModelConfig:
    """Saved inference settings. The runtime supplies the endpoint and credentials."""

    model_id: str
    temperature: float | None = None
    reasoning_effort: str | None = None
    verbosity: str | None = None
    stream: bool = False


@dataclass(frozen=True, kw_only=True)
class AgentDefinition:
    """An agent's authored behavior, independent of any particular conversation."""

    name: str
    model: ModelConfig
    instructions: tuple[str, ...]
    tool_assignments: list[dict[str, Any]] = field(default_factory=list)
    allow_step_tools: bool = False
    members: list[dict[str, Any]] = field(default_factory=list)
    skills: list[dict[str, str]] = field(default_factory=list)
    output_schema: dict[str, Any] | None = None
    schema_name: str = "Response"

    def build(
        self,
        system_message: str,
        messages: list[Message] | None = None,
        tools: list[dict[str, Any]] | None = None,
        observer: RepositoryHooks | None = None,
        *,
        session: TurnSession | None = None,
        selected_skill: str | None = None,
    ) -> Agent:
        """Build a fresh Strands agent using the Studio package factory contract."""
        return AgentFactory.build(
            self,
            system_message,
            messages,
            tools,
            observer,
            session=session,
            selected_skill=selected_skill,
        )


class AgentFactory:
    """Bind an agent definition to one runtime invocation."""

    @staticmethod
    def build(
        definition: AgentDefinition,
        system_message: str,
        messages: list[Message] | None = None,
        tools: list[dict[str, Any]] | None = None,
        observer: RepositoryHooks | None = None,
        *,
        session: TurnSession | None = None,
        selected_skill: str | None = None,
    ) -> Agent:
        """Apply tool policy and runtime options before constructing the agent."""
        if not isinstance(system_message, str) or not system_message.strip():
            raise ValueError("Runtime system instructions are required")
        if definition.members and observer is None:
            raise RuntimeError("This runtime cannot execute agent members.")

        options: dict[str, Any] = {}
        admitted = []
        if (
            observer is not None
            or tools
            or any(grant["enabled"] for grant in definition.tool_assignments)
        ):
            from marie.agent.repository_tools import (
                RepositoryHooks,
                repository_options,
                repository_tools,
            )

            descriptors = tools or []
            admitted = repository_tools(
                definition.tool_assignments, definition.allow_step_tools, descriptors
            )
            if observer is None:
                observer = RepositoryHooks(descriptors)
            if definition.members:
                admitted.extend(observer.specialists(definition.members))
            # Register specialists before selecting the sequential executor.
            options = repository_options(observer)

        if selected_skill is not None:
            active = next(
                (
                    skill
                    for skill in definition.skills
                    if skill["name"] == selected_skill
                ),
                None,
            )
            if active is None:
                raise ValueError("Skill is not assigned to this agent")
            system_message += (
                f"\n\nActive skill: {selected_skill}\n{active['instructions']}"
            )
        elif definition.skills:
            from strands.vended_plugins.skills import AgentSkills, Skill

            options["plugins"] = [
                AgentSkills(
                    skills=[Skill(**item) for item in definition.skills], strict=True
                )
            ]

        if session is not None:
            session_options = session.options()
            conflicts = session_options.keys() & options.keys()
            if conflicts:
                raise ValueError(f"Conflicting session options: {sorted(conflicts)}")
            options.update(session_options)

        model = definition.model
        params: dict[str, Any] = {
            key: value
            for key, value in (
                ("temperature", model.temperature),
                ("reasoning_effort", model.reasoning_effort),
                ("verbosity", model.verbosity),
            )
            if value is not None
        }
        if definition.output_schema is not None:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": definition.schema_name,
                    "strict": True,
                    "schema": definition.output_schema,
                },
            }
        return Agent(
            name=definition.name,
            system_prompt="\n\n".join((system_message, *definition.instructions)),
            model=openai_model(
                model.model_id,
                base_url=os.environ["MODEL_URL"],
                stream=model.stream,
                params=params,
            ),
            messages=messages,
            tools=admitted,
            callback_handler=None,
            **options,
        )
