"""Ask a reviewer before appending a document note to ./review-notes.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from strands import Agent, tool
from strands.vended_interventions.hitl import HumanInTheLoop

if __package__:
    from .utils import create_model
else:
    from utils import create_model


@tool
def record_review_note(document_id: str, note: str) -> str:
    """Append a document ID and its review note to the local review log."""
    entry = {"document_id": document_id, "note": note}
    with Path("review-notes.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return f"Recorded review note for {document_id}."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="OpenAI-compatible model ID")
    parser.add_argument(
        "--task",
        default="Record the note 'Total verified' for document INV-1042.",
        help="Document review request to send to the agent",
    )
    args = parser.parse_args()
    agent = Agent(
        model=create_model(args.model),
        tools=[record_review_note],
        interventions=[HumanInTheLoop(ask="stdio")],
        system_prompt=(
            "Use record_review_note to record the requested note. "
            "If the reviewer declines, acknowledge their decision and stop."
        ),
        callback_handler=None,
    )
    print(agent(args.task))


if __name__ == "__main__":
    main()
