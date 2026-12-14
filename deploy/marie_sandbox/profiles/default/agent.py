"""Run a Marie agent with its deployment's model, skills and remote tools."""

import json
import os
import sys

from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.tools.mcp import MCPClient
from strands.vended_plugins.skills import AgentSkills

from marie.agent import Agent, openai_model

request = json.load(sys.stdin)
model = openai_model(
    os.environ['MODEL_ID'],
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
with Agent(
    model=model,
    system_prompt=request['system_message'],
    plugins=[AgentSkills(skills=skills, strict=True)] if skills else [],
    tools=tools,
    # Preserve the worker's 128-message window plus one complete turn (66).
    conversation_manager=SlidingWindowConversationManager(window_size=194)
    if 'session' in request
    else None,
    callback_handler=None,
) as agent:
    if 'session' not in request:
        sys.stdout.write(str(agent(request['task'])).removesuffix('\n'))
    else:
        from strands.types import Snapshot

        previous = json.loads(request['session'])
        if previous is not None:
            if set(previous['data']) != {'messages'}:
                raise ValueError('Only conversation messages can be restored')
            agent.load_snapshot(Snapshot.from_dict(previous))
        result = agent(request['task'])
        if result.stop_reason != 'end_turn':
            raise ValueError('Expected a completed agent turn')
        snapshot = agent.take_snapshot(include=['messages']).to_dict()
        # Export only the completed turn. The worker owns prior history.
        messages = snapshot['data']['messages']
        start = next(
            i
            for i in reversed(range(len(messages)))
            if messages[i]['role'] == 'user' and 'text' in messages[i]['content'][0]
        )
        snapshot['data']['messages'] = messages[start:]
        sys.stdout.write(
            json.dumps(snapshot, ensure_ascii=False, separators=(',', ':'))
        )
