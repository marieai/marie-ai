"""Exercise SDK skill discovery and activation without a provider call."""

from pathlib import Path
from unittest.mock import Mock

from strands import Agent
from strands.models import Model
from strands.vended_plugins.skills import AgentSkills


def test_filesystem_skill_activates_on_one_agent(tmp_path: Path) -> None:
    skill_dir = tmp_path / "invoice-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: invoice-review\ndescription: Review invoice totals.\n---\n"
        "Compare the subtotal, taxes, and total.\n"
    )
    plugin = AgentSkills(skills=tmp_path)
    model = Mock(spec=Model)
    model.get_config.return_value = {"model_id": "unused"}
    agent = Agent(model=model, plugins=[plugin], callback_handler=None)
    other = Agent(model=model, plugins=[plugin], callback_handler=None)

    assert [skill.name for skill in plugin.get_available_skills(agent)] == [
        "invoice-review"
    ]
    assert plugin.get_activated_skills(agent) == []
    result = agent.tool.skills(skill_name="invoice-review")
    assert result["status"] == "success"
    assert "Compare the subtotal" in result["content"][0]["text"]
    assert plugin.get_activated_skills(agent) == ["invoice-review"]
    assert plugin.get_activated_skills(other) == []
