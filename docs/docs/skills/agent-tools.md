---
sidebar_position: 2
---

# Agent Tools

Strands supplies the `skills` tool through its `AgentSkills` plugin. The plugin discovers the configured skills, adds their names and descriptions to the prompt before invocation, and loads their full instructions on demand. Its activation state belongs to the individual agent.

## Inspect and activate a skill

Run this example from the Marie-AI source checkout with `OPENAI_MODEL` and `OPENAI_API_KEY` set. The direct tool call loads the instructions without invoking the model.

```python
import os
from pathlib import Path

from strands import Agent
from strands.vended_plugins.skills import AgentSkills

from marie.agent.runtime import openai_model

skills = AgentSkills(skills=Path("config/skills"))
agent = Agent(
    model=openai_model(os.environ["OPENAI_MODEL"]),
    plugins=[skills],
    callback_handler=None,
)
print([entry.name for entry in skills.get_available_skills(agent)])

result = agent.tool.skills(skill_name="document-extraction")
print(result["content"][0]["text"])
print(skills.get_activated_skills(agent))
```

The model can request the same tool during an ordinary conversation. For a filesystem skill, the returned text includes instructions, metadata, and available resource paths. The application chooses which filesystem or execution tools the agent receives.

## Configure the Marie executor

Set `skills.skill_paths` to an individual skill directory or a directory containing skills. The executor reads `SKILL.md` using the native SDK and registers the available skills on the request's agent.

```yaml
skills:
  enabled: true
  skill_paths:
    - config/skills
  default_skills:
    - document-extraction
  auto_match: true
```

Configured default skills contribute their instructions to the system prompt. A request can select an additional configured skill with its `skill_name`. With `auto_match: true` the model can also activate other configured skills through the native tool. With `auto_match: false`, the executor exposes only default and explicitly requested skills. If no paths are configured, the executor looks for `MARIE_SKILLS_PATH` or `config/skills`.
