"""Watch workflow events and verify the final checkpoint over HTTP.

Start the example server with uvicorn examples.agents.cancel_workflow_server:app.
Run this module to start and cancel a review, or pass --workflow-id to observe
a run started in another terminal.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

import httpx
from httpx_sse import aconnect_sse

TERMINAL_EVENTS = {
    "workflow_completed": "completed",
    "workflow_failed": "failed",
    "workflow_cancelled": "cancelled",
}


async def read_workflow(client: httpx.AsyncClient, url: str) -> dict[str, Any]:
    response = await client.get(url)
    response.raise_for_status()
    detail = response.json()
    print(
        f"GET {detail['workflow_id']} status={detail['status']} "
        f"current_agent={detail['current_agent']}",
        flush=True,
    )
    return detail


async def wait_for_reviewer(client: httpx.AsyncClient, url: str) -> None:
    while True:
        response = await client.get(url)
        if response.status_code != 404:  # State may still be initializing.
            response.raise_for_status()
            detail = response.json()
            if detail["status"] == "running" and detail["current_agent"] == "reviewer":
                print("GET running current_agent=reviewer", flush=True)
                return
            if detail["status"] in TERMINAL_EVENTS.values():
                raise RuntimeError(f"Workflow ended before cancellation: {detail}")
        await asyncio.sleep(0.05)


async def watch_workflow(url: str, workflow_id: str | None = None) -> None:
    url = url.rstrip("/")
    start_review = workflow_id is None
    # Marie sends a keepalive comment after 30 seconds of inactivity.
    timeout = httpx.Timeout(10, read=45)
    async with (
        asyncio.timeout(30 if start_review else None),
        httpx.AsyncClient(timeout=timeout) as client,
    ):
        async with aconnect_sse(client, "GET", f"{url}/sse") as stream:
            stream.response.raise_for_status()
            events = stream.aiter_sse()
            if (await anext(events)).event != "connected":
                raise RuntimeError("Expected the SSE connection acknowledgement")

            if start_review:
                response = await client.post(
                    url,
                    json={
                        "agents": ["reviewer"],
                        "goal": "Review invoice INV-1042.",
                        "config": {"timeout": 150},
                    },
                )
                response.raise_for_status()
                workflow_id = response.json()["workflow_id"]
            detail_url = f"{url}/{workflow_id}"
            if not start_review:
                detail = await read_workflow(client, detail_url)
                if detail["status"] in TERMINAL_EVENTS.values():
                    return  # Past events cannot be replayed.
            print(f"SSE connected {workflow_id}", flush=True)

            async for event in events:
                if not event.data or event.json().get("workflow_id") != workflow_id:
                    continue
                print(f"SSE {event.event} {workflow_id}", flush=True)
                if start_review and event.event == "workflow_started":
                    try:
                        async with asyncio.timeout(10):
                            await wait_for_reviewer(client, detail_url)
                    except TimeoutError as exc:
                        raise RuntimeError(
                            f"Timed out waiting for {detail_url} to report an active reviewer"
                        ) from exc
                    response = await client.post(f"{detail_url}/cancel")
                    response.raise_for_status()
                if event.event in TERMINAL_EVENTS:
                    expected_status = TERMINAL_EVENTS[event.event]
                    break
            else:
                raise RuntimeError("SSE stream closed before a terminal event")

        detail = await read_workflow(client, detail_url)
        if detail["status"] != expected_status or detail["current_agent"] is not None:
            raise RuntimeError(f"Checkpoint disagrees with {event.event}: {detail}")
        if start_review and expected_status != "cancelled":
            raise RuntimeError(f"Workflow ended before cancellation: {detail}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/agent-workflows")
    parser.add_argument(
        "--workflow-id", help="Observe an existing run without changing it"
    )
    args = parser.parse_args()
    asyncio.run(watch_workflow(args.url, args.workflow_id))
