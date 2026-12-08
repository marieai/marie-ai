"""Review a proposed Marie file write, then resume the agent with your decision."""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from marie.agent import Agent, openai_model
from marie.agent.tools.filesystem import FileWriteTool
from strands.types.interrupt import InterruptResponseContent
from strands.vended_interventions.hitl import HumanInTheLoop


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument(
        "--task",
        default="Append 'Invoice INV-1042 is ready for review.' to review-summary.txt.",
    )
    args = parser.parse_args()
    agent = Agent(
        model=openai_model(args.model),
        tools=[FileWriteTool()],
        interventions=[HumanInTheLoop()],
        system_prompt="Use file_write for the requested edit. If declined, report that and stop.",
        callback_handler=None,
    )
    result = agent(args.task)
    while result.stop_reason == "interrupt":
        decisions: list[InterruptResponseContent] = []
        for pending in result.interrupts:
            print(pending.reason)
            answer = input("Allow this write? [y/N] ").strip().lower()
            decisions.append(
                {
                    "interruptResponse": {
                        "interruptId": pending.id,
                        "response": answer in {"y", "yes"},
                    }
                }
            )
        result = agent(decisions)
    print(result)


if __name__ == "__main__":
    main()
