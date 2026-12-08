"""Start and resume an invoice review in separate processes on a local POSIX filesystem."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from marie.agent import Agent, openai_model, tool
from strands.session import SnapshotSessionManager
from strands.storage import LocalFileStorage
from strands.types.interrupt import InterruptResponseContent
from strands.vended_interventions.hitl import HumanInTheLoop

TASK = "Record the note 'Total verified' for invoice INV-1042."


@contextmanager
def _session_lock(root: Path, session_id: str) -> Iterator[None]:
    locks = root / "locks"
    locks.mkdir(exist_ok=True)
    with (locks / f"{session_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session-dir",
        type=Path,
        required=True,
        help="Private local session directory",
    )
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--aimock-url", default="http://127.0.0.1:4010")
    provider.add_argument("--model", help="OpenAI-compatible model ID")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start").add_argument("session_id")
    resume = commands.add_parser("resume")
    resume.add_argument("session_id")
    resume.add_argument("decision", choices=["approve", "deny"])
    args = parser.parse_args()

    root = args.session_dir.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        sessions = SnapshotSessionManager(
            args.session_id, storage=LocalFileStorage(str(root))
        )
    except ValueError as error:
        parser.error(str(error))
    receipt = root / "reviews" / f"{args.session_id}.json"

    @tool
    def record_review_note(invoice_id: str, note: str) -> str:
        """Record one approved invoice note for this review session."""
        receipt.parent.mkdir(exist_ok=True)
        entry = {"invoice_id": invoice_id, "note": note}
        if receipt.exists():
            if json.loads(receipt.read_text(encoding="utf-8")) != entry:
                raise ValueError("This session already recorded a different review.")
            return f"Already recorded {invoice_id} at {receipt}."
        # The session lock protects the staging file during publication and recovery.
        staged = receipt.with_suffix(".tmp")
        staged.write_text(json.dumps(entry) + "\n", encoding="utf-8")
        os.replace(staged, receipt)
        return f"Recorded {invoice_id} at {receipt}."

    model = (
        openai_model(args.model)
        if args.model
        else openai_model(
            "aimock", base_url=f"{args.aimock_url.rstrip('/')}/v1", api_key="unused"
        )
    )
    with (
        _session_lock(root, sessions.session_id),
        Agent(
            agent_id="invoice-reviewer",
            model=model,
            session_manager=sessions,
            interventions=[HumanInTheLoop()],
            tools=[record_review_note],
            system_prompt="Use record_review_note once and report its result. Stop if denied.",
            callback_handler=None,
        ) as agent,
    ):
        if args.command == "start":
            if agent.messages:
                parser.error(
                    "This session already exists. Resume it or use a new session ID."
                )
            result = agent(TASK)
        else:
            if not agent.messages:
                parser.error(f"Unknown review session: {args.session_id}")
            saved = agent.state.get("review_decision")
            if saved and saved["decision"] != args.decision:
                parser.error(
                    f"Decision already recorded for {args.session_id}: {saved['decision']}."
                )
            state = agent.take_snapshot(include=["interrupt_state"]).data[
                "interrupt_state"
            ]
            if not state["activated"]:
                print(f"No pending approval for {args.session_id}.")
                return
            if len(state["interrupts"]) != 1:
                parser.error(
                    "Expected a single proposed invoice note. Start a new session."
                )
            interrupt_id = next(iter(state["interrupts"]))
            if saved and saved["interrupt_id"] != interrupt_id:
                parser.error("This session already decided a different interrupt.")
            if not saved:
                # Bind the choice before the tool can publish a receipt.
                agent.state.set(
                    "review_decision",
                    {"interrupt_id": interrupt_id, "decision": args.decision},
                )
                sessions.sync_agent(agent)
            decision: InterruptResponseContent = {
                "interruptResponse": {
                    "interruptId": interrupt_id,
                    "response": args.decision == "approve",
                }
            }
            result = agent([decision])

        if result.stop_reason == "interrupt":
            if len(result.interrupts) != 1:
                parser.error(
                    "Expected a single proposed invoice note. Start a new session."
                )
            print(f"Pending approval for {args.session_id}.")
            print(result.interrupts[0].reason)
        else:
            print(result)


if __name__ == "__main__":
    main()
