import os
from uuid import uuid4

import pytest

from marie.agent_workflow.message import AgentMessage
from marie.agent_workflow.state import create_workflow_state
from marie.storage.database.agent_checkpoint import PostgresCheckpointStore
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.environ.get("MARIE_SENSOR_TEST_PORT"),
    reason="Requires a disposable PostgreSQL database",
)
async def test_workflow_checkpoint_round_trip() -> None:
    pool = AsyncPostgresConnectionPool()
    await pool.initialize(
        dict(
            hostname="127.0.0.1",
            port=int(os.environ["MARIE_SENSOR_TEST_PORT"]),
            username="postgres",
            password="",
            database="f10c_qualification",
        ),
        autocommit=True,
    )
    schema = f"checkpoint_{uuid4().hex}"
    try:
        await pool.execute(f"CREATE SCHEMA {schema}")
        store = PostgresCheckpointStore(pool, schema=schema)
        state = create_workflow_state(goal="Review invoice", workflow_id="wf-review")
        await store.save(state.workflow_id, state)
        assert await store.load(state.workflow_id) == state

        state.record_agent_start("reviewer")
        state.post_message(
            AgentMessage(sender="reviewer", receiver="__end__", content="A\0B")
        )
        state.shared_data = {"embedded": "A\0B", "literal": r"A\u0000B"}
        await store.save(state.workflow_id, state)
        assert await store.load(state.workflow_id) == state
    finally:
        try:
            await pool.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        finally:
            await pool.close()
