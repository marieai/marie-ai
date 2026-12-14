"""Native Box qualification on a Linux worker with the packaged workloads installed."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import urlopen
from uuid import uuid4

import pytest

from deploy.marie_sandbox.runner import run_workload


def test_slim_image_budget() -> None:
    image = os.getenv('MARIE_SANDBOX_TEST_IMAGE')
    if not image:
        pytest.skip('requires a locally built runtime image')
    size = int(
        subprocess.check_output(
            ['docker', 'image', 'inspect', '--format', '{{.Size}}', image], text=True
        )
    )
    assert 0 < size < 1_000_000_000, f'{image} is {size:,} bytes'


async def test_installed_box_executes_python_and_marie_wasm(tmp_path: Path) -> None:
    if 'MARIE_SANDBOX_BINARY' not in os.environ or 'MARIE_SANDBOX_PROFILES' not in os.environ:
        pytest.skip(
            'requires Box Core and installed profiles, including compiled node.wasm'
        )
    binary = Path(os.environ['MARIE_SANDBOX_BINARY'])
    profiles = Path(os.environ['MARIE_SANDBOX_PROFILES'])
    request = {
        'workload': 'python',
        'task': 'print(6 * 7)',
        'system_message': 'Run the task.',
    }
    assert (await run_workload(binary, profiles, request)).strip() == '42'

    marker = tmp_path / 'ungranted'
    marker.write_text('control')
    with pytest.raises(RuntimeError, match='Box workload failed'):
        await run_workload(
            binary,
            profiles,
            {**request, 'task': f'print(open({str(marker)!r}).read())'},
        )

    class Health(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_GET(self) -> None:
            self.send_response(200 if self.path == '/health' else 404)
            self.send_header('Content-Length', '5')
            self.end_headers()
            self.wfile.write(b'ready')

    local_profiles = tmp_path / 'profiles'
    wasm = local_profiles / 'wasm'
    shutil.copytree(profiles / 'wasm', wasm)
    with ThreadingHTTPServer(('127.0.0.1', 0), Health) as fixture:
        thread = Thread(target=fixture.serve_forever, daemon=True)
        thread.start()
        try:
            with (wasm / 'box.toml').open('a') as config:
                config.write(
                    '\n[egress.fixture]\ndestinations = ["fixture.test"]\n'
                    f'[[egress.fixture.backends]]\nurl = "http://127.0.0.1:{fixture.server_port}"\n'
                )
            policy = wasm / 'policy.dw'
            policy.write_text(
                """permit(principal == Box::Agent::"self", action == Box::Action::"net:connect", resource)
                when { context.input.host == "fixture.test" && context.input.port == 443 };
                permit(principal == Box::Agent::"self", action == Box::Action::"http:request", resource)
                when { context.input.host == "fixture.test" && context.input.port == 443
                    && context.input.method == "GET" && context.input.path == "/health" };"""
            )
            task = json.dumps(
                {
                    'env': json.dumps(
                        {
                            'method': 'GET',
                            'url': 'https://fixture.test/health',
                        }
                    )
                }
            )
            output = await run_workload(
                binary, local_profiles, {**request, 'workload': 'wasm', 'task': task}
            )
            [item] = json.loads(output)['items']
            record = json.loads(item['json'])
            assert (record['status'], record['body']) == (200, 'ready'), record
        finally:
            fixture.shutdown()
            thread.join()


async def test_box_marie_agent_uses_remote_tool(tmp_path: Path) -> None:
    fixture_url = os.getenv('MARIE_SANDBOX_AIMOCK_URL')
    if not fixture_url:
        pytest.skip('requires the agent-mcp.mjs fixture and installed Box workloads')
    profiles = Path(os.environ['MARIE_SANDBOX_PROFILES'])
    profile = tmp_path / 'default'
    shutil.copytree(profiles / 'default', profile)

    skills = profile / 'skills' / 'document-review'
    skills.mkdir(parents=True)
    (skills / 'SKILL.md').write_text(
        '---\nname: document-review\ndescription: Review a document classification.\n'
        '---\nUse the classify_document tool to look up the supplied document ID.\n'
    )
    config = profile / 'box.toml'
    template = config.read_text().split('[egress.model]')[0]
    config.write_text(
        template.replace(
            '[agent.env]',
            '[agent.env]\nMCP_SERVER_URL = "https://gateway.test/mcp"\n'
            'MCP_ALLOWED_TOOLS = "classify_document"\n'
            'MARIE_SKILLS_DIR = "{{profile_dir}}/skills"\n'
            'OPENAI_API_KEY = "unused-fixture-value"',
        ).replace('read = [', 'read = ["{{profile_dir}}/skills", ')
        + '\n[egress.model]\ndestinations = ["model.example.org"]\n'
        f'[[egress.model.backends]]\nurl = {json.dumps(fixture_url)}\n'
        + '\n[egress.tools]\ndestinations = ["gateway.test"]\n'
        f'[[egress.tools.backends]]\nurl = {json.dumps(fixture_url)}\n'
    )
    policy = profile / 'policy.dw'
    policy.write_text(
        policy.read_text()
        + '\npermit(principal == Box::Agent::"self", action == Box::Action::"net:connect", resource)\n'
        'when { context.input.host == "gateway.test" && context.input.port == 443 };\n'
        'permit(principal == Box::Agent::"self", action == Box::Action::"http:request", resource)\n'
        'when { context.input.host == "gateway.test" && context.input.port == 443 && '
        'context.input.path == "/mcp" && ["GET", "POST", "DELETE"].contains(context.input.method) };\n'
    )
    instruction = f'Return the document classification record. Request {uuid4()}.'
    async with asyncio.timeout(30):
        result = await run_workload(
            Path(os.environ['MARIE_SANDBOX_BINARY']),
            tmp_path,
            {
                'workload': 'default',
                'model': 'fixture-agent',
                'task': 'Classify document doc_12345.',
                'system_message': instruction,
            },
        )
    record = json.loads(result)
    assert record['document_id'] == 'doc_12345'
    assert record['primary_category'] == 'invoice'
    with urlopen(f'{fixture_url}/__aimock/journal', timeout=5) as response:
        journal = json.load(response)
    completion = next(
        entry['body']
        for entry in journal
        if entry['path'] == '/v1/chat/completions'
        and instruction in json.dumps(entry['body']['messages'])
    )
    assert 'Review a document classification.' in json.dumps(completion['messages'])
    assert {tool['function']['name'] for tool in completion['tools']} == {
        'classify_document',
        'skills',
    }
