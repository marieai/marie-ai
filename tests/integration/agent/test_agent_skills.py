"""Exercise configured skills at the executor's request boundary."""

from pathlib import Path

import pytest
from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.agent import AgentExecutor
from tests.agent.reply_model import ReplyModel


@pytest.mark.asyncio
async def test_executor_supplies_selected_skill_prompt(tmp_path: Path) -> None:
    skill = tmp_path / "skills" / "check-totals"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: check-totals\ndescription: Validate invoice totals.\n---\n"
        "Verify the tax amount for every line.\n"
    )
    other = skill.parent / "check-dates"
    other.mkdir()
    (other / "SKILL.md").write_text(
        "---\nname: check-dates\ndescription: Validate invoice dates.\n---\nInspect the dates.\n"
    )
    config = tmp_path / "agent.yml"
    config.write_text(
        f"skills:\n  enabled: true\n  skill_paths:\n    - {skill.parent}\n"
    )
    prompts = []

    class CapturePrompt(ReplyModel):
        async def stream(self, messages, tool_specs, system_prompt, **kwargs):
            prompts.append((system_prompt, [spec["name"] for spec in tool_specs]))
            async for event in super().stream(
                messages, tool_specs, system_prompt, **kwargs
            ):
                yield event

    executor = AgentExecutor(config_path=str(config), model=CapturePrompt("Checked."))
    result = await executor.execute_endpoint(
        DocList[TextDoc]([TextDoc(text="Check these totals.")]),
        parameters={"skill_name": "check-totals"},
    )
    assert result[0].text == "Checked."
    prompt, tools = prompts[0]
    assert "Verify the tax amount for every line." in prompt
    assert prompt.count("check-totals") == 1
    assert "check-dates" in prompt
    assert "skills" in tools
