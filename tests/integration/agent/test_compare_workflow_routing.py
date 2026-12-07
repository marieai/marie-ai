"""Exercise the routing comparison with native, offline Strands agents."""

from __future__ import annotations

import pytest

from examples.agents.compare_workflow_routing import run_comparison


@pytest.mark.asyncio
async def test_only_message_driven_routing_completes_the_requested_correction() -> None:
    invoice = 'Invoice: INV-78\nTotal: 349.00\n\nPayment terms\nCurrency: CAD'
    runs = await run_comparison(invoice)
    sequential = runs['SequentialRoutingPolicy']
    dynamic = runs['MessageDrivenRoutingPolicy']

    assert [step.agent_name for step in sequential.results] == [
        'extraction',
        'validation',
    ]
    assert sequential.results[-1].output['status'] == 'needs_correction'
    assert sequential.results[-1].output['missing'] == ['Currency']
    assert [step.output for step in dynamic.results[:2]] == [
        step.output for step in sequential.results
    ]
    assert [step.agent_name for step in dynamic.results] == [
        'extraction',
        'validation',
        'extraction',
        'validation',
    ]
    assert [msg.receiver for msg in dynamic.workflow_state.mailbox] == [
        'extraction',
        'validation',
        'extraction',
        'validation',
        '__end__',
    ]
    assert dynamic.results[-1].output['status'] == 'validated'
    assert dynamic.results[-1].output['fields'] == {
        'Invoice': 'INV-78',
        'Total': '349.00',
        'Currency': 'CAD',
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('currency_line', 'status', 'steps'),
    [('\nCurrency: EUR', 'validated', 2), ('', 'needs_review', 4)],
)
async def test_routing_depends_on_currency_in_the_document(
    currency_line: str, status: str, steps: int
) -> None:
    runs = await run_comparison(f'Invoice: INV-3\nTotal: 51.20{currency_line}')
    dynamic = runs['MessageDrivenRoutingPolicy']

    assert len(dynamic.results) == steps
    assert dynamic.results[-1].output['status'] == status
    assert dynamic.workflow_state.mailbox[-1].receiver == '__end__'
