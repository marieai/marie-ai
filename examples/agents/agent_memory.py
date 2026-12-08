"""Start a fresh agent conversation with user-scoped Mem0 memory."""

import argparse
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from marie.agent import Agent, openai_model
from marie.agent.memory import Mem0Store
from strands.memory import MemoryManager


async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", help="A preference to remember or a question to ask")
    parser.add_argument("--user", default="demo-user", help="Local demo user")
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=Path.home() / ".marie" / "agent-memory-demo",
        help="Directory for the demo's Qdrant vectors and SQLite history",
    )
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL") or "gpt-4o-mini")
    args = parser.parse_args()

    from mem0 import AsyncMemory

    args.store_dir.mkdir(parents=True, exist_ok=True)
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_URL")
    client = AsyncMemory.from_config(
        {
            "llm": {
                "provider": "openai",
                "config": {"model": args.model, "openai_base_url": base_url},
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": os.getenv(
                        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
                    ),
                    "openai_base_url": base_url,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": str(args.store_dir / "vectors"),
                    "embedding_model_dims": int(
                        os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536")
                    ),
                },
            },
            "history_db_path": str(args.store_dir / "history.sqlite"),
        }
    )
    store = Mem0Store(client, tenant_id="memory-demo", user_id=args.user)
    manager = MemoryManager(stores=[store], search_tool_config=False)
    agent = Agent(
        model=openai_model(args.model),
        memory_manager=manager,
        system_prompt="Use the user's saved preferences. If a preference is unknown, say so.",
        callback_handler=None,
    )
    result = await agent.invoke_async(args.message)
    await manager.flush()
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
