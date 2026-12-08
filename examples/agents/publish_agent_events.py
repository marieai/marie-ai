"""Publish a business event from a running agent tool to a Marie subscriber."""

from __future__ import annotations

import argparse
import asyncio
import json
from uuid import uuid4

from dotenv import load_dotenv
from marie.agent import Agent, openai_model, tool
from strands.models import Model

from marie.job.event_publisher import EventPublisher

TOTAL_CHECKED = "invoice.total_checked"
SAMPLE_TASK = "Check invoice INV-1042. The line totals are 1250 and 750 cents and the stated total is 2000 cents."


async def review_invoice(
    model: Model, publisher: EventPublisher, job_id: str, task: str
) -> str:
    """Run an agent that publishes its invoice check before returning the result to the model."""

    @tool
    async def check_invoice_total(
        invoice_id: str, line_totals_cents: list[int], stated_total_cents: int
    ) -> str:
        """Compare the line totals with the stated invoice total, in cents."""
        computed = sum(line_totals_cents)
        matches = computed == stated_total_cents
        await publisher.publish(
            TOTAL_CHECKED,
            {
                "job_id": job_id,
                "invoice_id": invoice_id,
                "computed_total_cents": computed,
                "stated_total_cents": stated_total_cents,
                "matches": matches,
            },
        )
        verdict = "matches" if matches else "differs from"
        return f"{invoice_id}: the computed total of {computed} cents {verdict} the stated total of {stated_total_cents} cents."

    with Agent(
        model=model,
        tools=[check_invoice_total],
        system_prompt="Use check_invoice_total for the supplied invoice and report the tool's finding.",
        callback_handler=None,
    ) as agent:
        return str(await agent.invoke_async(task))


async def print_event(event_type: str, payload: dict) -> None:
    print(f"[subscriber] {event_type} {json.dumps(payload)}", flush=True)


async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--aimock-url", default="http://127.0.0.1:4010")
    provider.add_argument(
        "--model", help="OpenAI-compatible model ID for your provider"
    )
    parser.add_argument("--task", default=SAMPLE_TASK)
    args = parser.parse_args()
    if args.model:
        model = openai_model(args.model)
    else:
        model = openai_model(
            "aimock", base_url=f"{args.aimock_url.rstrip('/')}/v1", api_key="unused"
        )
    publisher = EventPublisher(publish_blocking=True)
    publisher.subscribe(TOTAL_CHECKED, print_event)
    try:
        reply = await review_invoice(model, publisher, str(uuid4()), args.task)
    finally:
        await publisher.stop()
    print(f"[agent] {reply}")


if __name__ == "__main__":
    asyncio.run(main())
