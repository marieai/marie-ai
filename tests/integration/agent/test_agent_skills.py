"""Exercise configured skills at the executor's request boundary."""

from pathlib import Path

import pytest
from docarray import DocList
from docarray.documents import TextDoc
from tests.agent.reply_model import ReplyModel

from marie.executor.agent import AgentExecutor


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


@pytest.mark.asyncio
async def test_skills_follow_request_organization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uuid import uuid4

    from marie.constants import DEFAULT_TENANT_UUID as zero

    monkeypatch.setenv("MARIE_DEFAULT_MOUNT", str(tmp_path))
    a, b = str(uuid4()), str(uuid4())

    def write(org: str, name: str, contents: str) -> Path:
        folder = tmp_path / "organizations" / org / zero / "config" / "skills" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Test skill\n---\n{contents}\n"
        )
        return folder

    write(zero, "check", "Published procedure")
    private = write(a, "check", "Private procedure")
    write(a, "internal", "A only")
    linked = write(b, "dummy", "Another skill").parent / "foreign"
    linked.symlink_to(private, target_is_directory=True)
    config = tmp_path / "agent.yml"
    config.write_text(f"skills:\n  enabled: true\n  skill_paths: [{private.parent}]\n")
    prompts = []

    class Capture(ReplyModel):
        async def stream(self, messages, tool_specs, system_prompt, **kwargs):
            prompts.append(system_prompt)
            async for event in super().stream(
                messages, tool_specs, system_prompt, **kwargs
            ):
                yield event

    executor = AgentExecutor(config_path=str(config), model=Capture("Done"))
    for org in (a, b, a):
        await executor.execute_endpoint(
            DocList[TextDoc]([TextDoc(text="Check")]),
            parameters={
                "skill_name": "check",
                "organization_id": org,
                "workspace_id": str(uuid4()),
            },
        )
        if org == b:
            write(a, "check", "Updated procedure")
    assert "Private procedure" in prompts[0]
    assert "Published procedure" in prompts[1]
    assert "Private procedure" not in prompts[1] and "internal" not in prompts[1]
    assert "Updated procedure" in prompts[2]
    assert not executor._request_skills({"run_owner": "leased"})
