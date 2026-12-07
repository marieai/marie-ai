"""Compare two Marie routing policies on the same invoice and Strands agents.

Run with: python -m examples.agents.compare_workflow_routing
"""

from __future__ import annotations

import asyncio
from ast import literal_eval
from collections.abc import AsyncIterator
from typing import Any, Literal

from marie.agent import Agent
from pydantic import BaseModel, Field
from strands.models import Model
from strands.types.content import Messages
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolSpec

from marie.agent_workflow import (
    MessageDrivenRoutingPolicy,
    SequentialRoutingPolicy,
    WorkflowCoordinator,
    WorkflowResult,
)
from marie.executor.agent.config import CoordinationConfig

SAMPLE_INVOICE = """Invoice: INV-1042
Total: 480.00

Remittance instructions
Currency: USD"""
REQUIRED_FIELDS = ('Invoice', 'Total', 'Currency')


class InvoiceHandoff(BaseModel):
    """Invoice data and the agent requested to handle it next."""

    fields: dict[str, str]
    scan: Literal['header', 'full document']
    status: Literal['extracted', 'needs_correction', 'needs_review', 'validated']
    next_agent: Literal['extraction', 'validation', '__end__']
    missing: list[str] = Field(default_factory=list)


def _handoff(role: str, messages: Messages) -> InvoiceHandoff:
    document = messages[0]['content'][0]['text']
    # Marie threads each preceding agent's output into an assistant text block.
    previous = None
    for message in reversed(messages):
        if message['role'] == 'assistant':
            previous = InvoiceHandoff.model_validate(
                literal_eval(message['content'][-1]['text'])
            )
            break

    if role == 'extraction':
        correction = previous is not None and previous.status == 'needs_correction'
        source = document if correction else document.partition('\n\n')[0]
        fields = {}
        for line in source.splitlines():
            label, _, value = line.partition(':')
            if label in REQUIRED_FIELDS and value.strip():
                fields[label] = value.strip()
        return InvoiceHandoff(
            fields=fields,
            scan='full document' if correction else 'header',
            status='extracted',
            next_agent='validation',
        )

    if previous is None:
        raise ValueError('Validation requires an extraction handoff.')
    missing = [field for field in REQUIRED_FIELDS if field not in previous.fields]
    needs_correction = bool(missing) and previous.scan == 'header'
    status = 'needs_review' if missing else 'validated'
    return InvoiceHandoff(
        fields=previous.fields,
        scan=previous.scan,
        status='needs_correction' if needs_correction else status,
        next_agent='extraction' if needs_correction else '__end__',
        missing=missing,
    )


class InvoiceModel(Model):
    """An offline model that submits the domain rules' handoff to Strands."""

    def __init__(self, role: str) -> None:
        self.role = role
        self.config = {'model_id': 'offline-invoice'}

    def get_config(self) -> dict[str, Any]:
        return self.config

    def update_config(self, **kwargs: Any) -> None:
        self.config.update(kwargs)

    def structured_output(
        self,
        output_model: type[BaseModel],
        prompt: Messages,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[dict]:
        raise NotImplementedError(
            'This example uses the native structured-output tool.'
        )

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        handoff = _handoff(self.role, messages)
        yield {'messageStart': {'role': 'assistant'}}
        yield {
            'contentBlockStart': {
                'start': {
                    'toolUse': {
                        'toolUseId': 'invoice-handoff',
                        'name': InvoiceHandoff.__name__,
                    }
                }
            }
        }
        yield {
            'contentBlockDelta': {
                'delta': {'toolUse': {'input': handoff.model_dump_json()}}
            }
        }
        yield {'contentBlockStop': {}}
        yield {'messageStop': {'stopReason': 'tool_use'}}


def _agent(role: str) -> Agent:
    return Agent(
        name=role,
        model=InvoiceModel(role),
        structured_output_model=InvoiceHandoff,
        callback_handler=None,
    )


async def run_comparison(invoice: str = SAMPLE_INVOICE) -> dict[str, WorkflowResult]:
    """Run the two policies with identical input, factories and domain rules."""
    factories = {
        'extraction': lambda: _agent('extraction'),
        'validation': lambda: _agent('validation'),
    }
    messages: Messages = [{'role': 'user', 'content': [{'text': invoice}]}]
    runs = {}
    for policy in (
        SequentialRoutingPolicy(['extraction', 'validation']),
        MessageDrivenRoutingPolicy(),
    ):
        coordinator = WorkflowCoordinator(
            CoordinationConfig(topology='workflow'),
            routing_policy=policy,
            agent_factories=factories,
        )
        result = await coordinator.run(messages, initial_agent='extraction')
        if not result.all_succeeded:
            raise RuntimeError(
                next(step.error for step in result.results if not step.is_success)
            )
        runs[type(policy).__name__] = result
    return runs


async def main() -> None:
    """Print the executed sequence and each requested handoff."""
    for name, result in (await run_comparison()).items():
        print(f'\n{name}: ' + ' -> '.join(step.agent_name for step in result.results))
        for step in result.results:
            handoff = InvoiceHandoff.model_validate(step.output)
            detail = ', '.join(
                f'{key}={value}' for key, value in handoff.fields.items()
            )
            if handoff.missing:
                detail += f", missing {', '.join(handoff.missing)}"
            print(
                f'  {step.agent_name} ({handoff.scan})  {handoff.status}  {detail}'
                f'  -> requested {handoff.next_agent}'
            )
        if result.results[-1].output['next_agent'] != '__end__':
            print(
                '  The configured sequence ended with an outstanding correction request.'
            )


if __name__ == '__main__':
    asyncio.run(main())
