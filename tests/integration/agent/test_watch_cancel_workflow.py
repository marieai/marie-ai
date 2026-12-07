"""Run the cancellation client against a live workflow API over loopback."""

from __future__ import annotations

import asyncio
import socket
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
import uvicorn


@pytest_asyncio.fixture
async def url() -> AsyncIterator[str]:
    from examples.agents.cancel_workflow_server import app

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if serving.done():
                        await serving
                        pytest.fail("Workflow API stopped during startup")
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}/api/agent-workflows"
        finally:
            server.should_exit = True
            await serving


@asynccontextmanager
async def watch_client(
    url: str, *args: str
) -> AsyncIterator[asyncio.subprocess.Process]:
    client = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "examples.agents.watch_cancel_workflow",
        "--url",
        url,
        *args,
        cwd=Path(__file__).resolve().parents[3],
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(40):
            yield client
    finally:
        if client.returncode is None:
            client.kill()
            await client.wait()


@pytest.mark.asyncio
async def test_client_watches_and_cancels_active_specialist(url: str) -> None:
    async with watch_client(url) as client:
        stdout, stderr = await client.communicate()
        assert client.returncode == 0, stderr.decode()
    output = stdout.decode()
    assert "workflow_started" in output
    assert "current_agent=reviewer" in output
    assert "workflow_cancelled" in output

    async with httpx.AsyncClient() as observer:
        response = await observer.get(f"{url}/checkpoints")
        response.raise_for_status()
        matching = [
            item
            for item in response.json()["checkpoints"]
            if item["workflow_id"] in output
        ]
        (checkpoint,) = matching
        assert checkpoint["status"] == "cancelled"
        response = await observer.get(f"{url}/{checkpoint['workflow_id']}")
        response.raise_for_status()
        assert response.json()["status"] == "cancelled"
        assert response.json()["current_agent"] is None


@pytest.mark.asyncio
async def test_observer_sees_cancellation_requested_by_another_client(url: str) -> None:
    async with httpx.AsyncClient() as operator:
        response = await operator.post(
            url,
            json={
                "goal": "Review invoice",
                "agents": ["reviewer"],
                "config": {"timeout": 150},
            },
        )
        response.raise_for_status()
        workflow_id = response.json()["workflow_id"]
        async with watch_client(url, "--workflow-id", workflow_id) as watcher:
            while line := await watcher.stdout.readline():
                if line.decode().strip() == f"SSE connected {workflow_id}":
                    break
            else:
                pytest.fail((await watcher.stderr.read()).decode())
            response = await operator.get(f"{url}/{workflow_id}")
            response.raise_for_status()
            assert response.json()["current_agent"] == "reviewer"
            response = await operator.post(f"{url}/{workflow_id}/cancel")
            response.raise_for_status()
            stdout, stderr = await watcher.communicate()
            assert watcher.returncode == 0, stderr.decode()
            assert f"SSE workflow_cancelled {workflow_id}" in stdout.decode()
            assert f"GET {workflow_id} status=cancelled" in stdout.decode()
