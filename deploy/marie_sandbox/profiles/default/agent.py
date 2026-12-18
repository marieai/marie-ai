"""Run the selected agent model with this workload's skills and remote tools."""

import json
import os
import sys

from marie.agent.turn_session import TurnSession
from strands.tools.mcp import MCPClient
from strands.vended_plugins.skills import AgentSkills

from marie.agent import Agent, openai_model

request = json.load(sys.stdin)
model = openai_model(
    request['model'],
    base_url=os.environ['MODEL_URL'],
    stream=False,
)
tools = []
if gateway := os.getenv('MCP_SERVER_URL'):
    allowed = os.getenv('MCP_ALLOWED_TOOLS', '').split()
    if not allowed:
        raise ValueError('Set MCP_ALLOWED_TOOLS for the configured MCP server')
    tools.append(MCPClient(url=gateway, tool_filters={'allowed': allowed}))

skills = os.getenv('MARIE_SKILLS_DIR')
session = TurnSession(request['session']) if 'session' in request else None
with Agent(
    model=model,
    system_prompt=request['system_message'],
    plugins=[AgentSkills(skills=skills, strict=True)] if skills else [],
    tools=tools,
    callback_handler=None,
    **(session.options() if session else {}),
) as agent:
    if session is None:
        sys.stdout.write(str(agent(request['task'])).removesuffix('\n'))
    else:
        result = agent(request['task'])
        if result.stop_reason != 'end_turn':
            raise ValueError('Expected a completed agent turn')
        snapshot = session.completed(request['task'])
        sys.stdout.write(
            json.dumps(snapshot, ensure_ascii=False, separators=(',', ':'))
        )
