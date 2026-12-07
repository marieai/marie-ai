---
sidebar_position: 1
---

# Skills

A skill is a directory containing a `SKILL.md` file. The Strands `AgentSkills` plugin makes the skill's name and description available to the model. When the model calls the SDK's `skills` tool, it receives the full instructions and a list of associated resource files.

## Create a skill

For example, create `skills/invoice-review/SKILL.md` with the following content.

```markdown
---
name: invoice-review
description: Review invoice amounts and identify discrepancies.
---

Compare the sum of the line items with the subtotal. Add taxes and discounts
and report any difference from the printed total. Cite the relevant page.
```

Put supporting files in `references/`, `scripts/`, or `assets/` inside the skill directory. Give the agent any tools it needs to use those resources. Skill instructions describe how to perform a task. Tool registration controls the operations the agent can execute.

## Supply skills to an agent

```python
import os
from pathlib import Path

from strands import Agent
from strands.vended_plugins.skills import AgentSkills

from marie.agent.runtime import openai_model

skills = AgentSkills(skills=Path("skills"))
agent = Agent(
    model=openai_model(os.environ["OPENAI_MODEL"]),
    plugins=[skills],
    callback_handler=None,
)
print(agent("Use the invoice-review skill to explain how to check an invoice."))
```

In the Marie source checkout, `config/skills/` contains example skills for document extraction, code analysis, and retrieval. To inspect the loaded catalog, activation state, and executor settings, see [agent tools](./agent-tools.md).
