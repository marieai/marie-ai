"""Apply Marie tool policies before Strands dispatches a tool call."""

from marie.agent.guardrails.chain import GuardrailChain
from marie.agent.guardrails.result import GuardrailAction
from strands.hooks import BeforeToolCallEvent, HookProvider, HookRegistry


class ToolGuardrails(HookProvider):
    def __init__(self, chain: GuardrailChain) -> None:
        self.chain = chain

    def register_hooks(self, registry: HookRegistry) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before_tool_call)

    async def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        name = event.tool_use["name"]
        result = await self.chain.run(name, {"phase": "tool_call", "tool_name": name})
        if result.action == GuardrailAction.BLOCK:
            event.cancel_tool = (
                result.results[-1].message or "Tool blocked by guardrail"
            )
        elif result.action == GuardrailAction.ESCALATE:
            event.cancel_tool = "Tool requires human approval"
