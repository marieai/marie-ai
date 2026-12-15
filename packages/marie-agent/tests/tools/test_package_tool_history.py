import json

from marie.agent.repository_tools import session_tool_snapshot


def test_large_tool_turn_retains_call_ids_status_and_final_answer():
    messages = [{"role": "user", "content": [{"text": "Find the defaults"}]}]
    for i in range(64):
        call = {"toolUseId": str(i), "name": "lookup", "input": {"method": "BRANCH"}}
        result = {
            "toolUseId": str(i),
            "status": "success",
            "content": [{"text": "x" * 10000}],
        }
        messages.append({"role": "assistant", "content": [{"toolUse": call}]})
        messages.append({"role": "user", "content": [{"toolResult": result}]})
    messages.append({"role": "assistant", "content": [{"text": "Found the defaults"}]})
    snapshot = {"data": {"messages": messages}}
    assert json.loads(session_tool_snapshot(snapshot, 1_000_000)) == snapshot
    encoded = session_tool_snapshot(snapshot, 65536)
    assert len(encoded.encode()) <= 65536
    retained = json.loads(encoded)["data"]["messages"]
    assert retained[0] == messages[0] and retained[-1] == messages[-1]
    for i, (use, reply) in enumerate(
        zip(retained[1:-1:2], retained[2:-1:2], strict=True)
    ):
        assert use["content"][0]["toolUse"] == {
            "toolUseId": str(i),
            "name": "lookup",
            "input": {},
        }
        assert reply["content"][0]["toolResult"]["toolUseId"] == str(i)
        assert reply["content"][0]["toolResult"]["status"] == "success"
