"""Exercise standalone examples against a local Chat Completions endpoint."""

import json
import os
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from threading import Thread

import pytest


def run_tool_example(
    tmp_path: Path,
    script_name: str,
    task: str,
    tool_name: str,
    arguments: dict,
    final_text: str,
    stdin: str = "",
) -> tuple[str, str]:
    requests = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, request))
            call = {
                "id": "tool-1",
                "type": "function",
                "function": {"name": tool_name, "arguments": json.dumps(arguments)},
            }
            if len(requests) == 1:
                message = {"role": "assistant", "tool_calls": [call]}
                reason = "tool_calls"
            else:
                message = {"role": "assistant", "content": final_text}
                reason = "stop"

            if request["stream"]:
                if "tool_calls" in message:
                    call["index"] = 0
                choices = [
                    {"index": 0, "delta": message, "finish_reason": None},
                    {"index": 0, "delta": {}, "finish_reason": reason},
                ]
                frames = [
                    {
                        "id": "smoke",
                        "created": 1,
                        "model": "smoke",
                        "object": "chat.completion.chunk",
                        "choices": [choice],
                    }
                    for choice in choices
                ]
                body = (
                    "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
                    + "data: [DONE]\n\n"
                )
                content_type = "text/event-stream"
            else:
                body = json.dumps(
                    {
                        "id": "smoke",
                        "created": 1,
                        "model": "smoke",
                        "object": "chat.completion",
                        "choices": [
                            {"index": 0, "message": message, "finish_reason": reason}
                        ],
                    }
                )
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body.encode())

    source = Path(__file__).resolve().parents[3] / "examples/agents"
    examples = tmp_path / "examples"
    examples.mkdir()
    script = shutil.copy(source / script_name, examples)
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        (tmp_path / ".env").write_text(
            f"OPENAI_API_URL=http://127.0.0.1:{server.server_port}/v1\n"
            "OPENAI_API_KEY=local-test\n"
            "OPENAI_MODEL=smoke\n",
            encoding="utf-8",
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            proc = subprocess.run(
                [sys.executable, script, "--task", task],
                cwd=tmp_path,
                env={
                    key: value
                    for key, value in os.environ.items()
                    if not key.startswith("OPENAI_") and key != "PYTHON_DOTENV_DISABLED"
                },
                input=stdin,
                capture_output=True,
                text=True,
                timeout=40,
            )
        finally:
            server.shutdown()
            thread.join()
    assert proc.returncode == 0, proc.stderr
    assert [path for path, _ in requests] == ["/v1/chat/completions"] * 2
    first, second = (body for _, body in requests)
    assert first["model"] == "smoke"
    assert any(tool["function"]["name"] == tool_name for tool in first["tools"])
    result = next(msg for msg in second["messages"] if msg["role"] == "tool")
    assert result["tool_call_id"] == "tool-1"
    content = result["content"]
    if isinstance(content, list):
        content = "".join(block["text"] for block in content)
    return proc.stdout, content


def test_simple_agent_executes_add(tmp_path: Path) -> None:
    stdout, content = run_tool_example(
        tmp_path, "agent_simple.py", "Add 5 and 3", "add", {"a": 5, "b": 3}, "8"
    )
    assert json.loads(content)["result"] == 8
    assert stdout.strip().splitlines()[-1] == "8"


def test_simple_agent_runs_as_module() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "examples.agents.agent_simple", "--help"],
        cwd=Path(__file__).resolve().parents[3],
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "--task" in result.stdout


@pytest.mark.skipif(
    not os.getenv("MARIE_AGENT_AIMOCK_URL") or find_spec("mem0") is None,
    reason="Requires AIMock and the marie-agent memory extra",
)
def test_mem0_recalls_preferences_across_processes(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[3] / "examples/agents/agent_memory.py"
    env = {
        **os.environ,
        "OPENAI_BASE_URL": os.environ["MARIE_AGENT_AIMOCK_URL"].rstrip("/") + "/v1",
        "OPENAI_API_KEY": "unused",
        "OPENAI_MODEL": "memory-demo",
        "OPENAI_EMBEDDING_MODEL": "memory-embedding",
        "OPENAI_EMBEDDING_DIMENSIONS": "3",
        "MEM0_DIR": str(tmp_path / "mem0"),
        "MEM0_TELEMETRY": "false",
        "PYTHON_DOTENV_DISABLED": "1",
    }
    question = "Which currency do I prefer for invoice summaries?"
    for user, message, expected in [
        ("alice", "I prefer my invoice summaries in euros.", "Preference noted."),
        ("alice", question, "Euros."),
        ("bob", question, "Unknown."),
    ]:
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--store-dir",
                str(tmp_path),
                "--user",
                user,
                message,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip().endswith(expected), (result.stdout, result.stderr)


@pytest.mark.parametrize("decision", ["y", "n"])
def test_review_note_requires_human_approval(tmp_path: Path, decision: str) -> None:
    note = {"document_id": "INV-1042", "note": "Total verified"}
    stdout, result = run_tool_example(
        tmp_path,
        "human_in_the_loop.py",
        "Record a review note",
        "record_review_note",
        note,
        "Review finished",
        stdin=decision + "\n",
    )
    assert "INV-1042" in stdout and "Total verified" in stdout
    log = tmp_path / "review-notes.jsonl"
    if decision == "y":
        assert [json.loads(line) for line in log.read_text().splitlines()] == [note]
        assert "Recorded" in result
    else:
        assert not log.exists()
        assert "denied" in result.lower()


@pytest.mark.parametrize("decision", ["yes", "no"])
def test_marie_file_write_waits_for_review(tmp_path: Path, decision: str) -> None:
    report = tmp_path / "review-summary.txt"
    report.write_text("Original draft\n", encoding="utf-8")
    content = "Invoice INV-1042 is ready for review.\n"
    stdout, result = run_tool_example(
        tmp_path,
        "marie_agent_human_in_the_loop.py",
        "Append the invoice summary",
        "file_write",
        {"path": report.name, "content": content, "append": True},
        "Review finished",
        stdin=decision + "\n",
    )
    assert report.name in stdout and content.strip() in stdout
    if decision == "yes":
        assert report.read_text(encoding="utf-8") == "Original draft\n" + content
        assert json.loads(result)["success"]
    else:
        assert report.read_text(encoding="utf-8") == "Original draft\n"
        assert "confirmation_failed" in result.lower()


@pytest.mark.skipif(
    not os.getenv("MARIE_AGENT_AIMOCK_URL"),
    reason="Requires the agent MCP AIMock fixture",
)
@pytest.mark.parametrize("mode", ["aimock", "approve", "deny"])
def test_agent_uses_remote_mcp_tool(mode: str) -> None:
    url = os.environ["MARIE_AGENT_AIMOCK_URL"].rstrip("/")
    script = (
        Path(__file__).resolve().parents[3] / "examples/agents/mcp_document_agent.py"
    )
    command = [sys.executable, str(script)]
    env = {**os.environ, "PYTHON_DOTENV_DISABLED": "1"}
    if mode == "approve":
        # Exercise the independent model and MCP endpoint configuration.
        env.update(
            OPENAI_BASE_URL=f"{url}/v1",
            OPENAI_MODEL="aimock",
            OPENAI_API_KEY="unused",
            MCP_SERVER_URL=f"{url}/mcp",
        )
    else:
        command.extend(["--aimock-url", url])
    if mode != "aimock":
        command.append("--review")

    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        input="n\n" if mode == "deny" else "y\n",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    if mode != "aimock":
        assert 'Approve "classify_document"' in proc.stdout
    if mode == "deny":
        assert "denied" in proc.stdout.lower()
        assert "primary_category" not in proc.stdout
    else:
        # The SDK's interactive prompt shares a line with the returned JSON.
        classification = json.loads(proc.stdout.rpartition("(y/n): ")[2])
        assert classification["document_id"] == "doc_12345"
        assert classification["primary_category"] == "invoice"


@pytest.mark.skipif(
    not os.getenv("MARIE_AGENT_AIMOCK_URL"),
    reason="Requires the agent MCP AIMock fixture",
)
def test_planner_delegates_using_the_classification_result() -> None:
    script = (
        Path(__file__).resolve().parents[3]
        / "examples/agents/planning_with_subagents.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--aimock-url",
            os.environ["MARIE_AGENT_AIMOCK_URL"],
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    trace = proc.stdout.strip().splitlines()
    routing_step = next(
        line for line in trace if line.startswith("Delegate to queue_reviewer: ")
    )
    assert json.loads(routing_step.removeprefix("Delegate to queue_reviewer: ")) == {
        "document_id": "doc_12345",
        "primary_category": "invoice",
        "confidence": 0.97,
        "all_categories": [
            {"name": "invoice", "confidence": 0.97},
            {"name": "financial", "confidence": 0.92},
        ],
    }
    milestones = [
        "  [pending] Recommend a review queue",
        "Delegate to document_classifier: Classify document doc_12345.",
        "  [in_progress] Recommend a review queue",
        routing_step,
        "  [completed] Recommend a review queue",
        "Classified as invoice (97% confidence). Send doc_12345 to accounts payable.",
    ]
    positions = [trace.index(line) for line in milestones]
    assert positions == sorted(positions)
