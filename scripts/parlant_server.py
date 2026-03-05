from __future__ import annotations

import asyncio
import os
from pathlib import Path

from parlant.bin.server import StartupParameters, start_parlant
from parlant.core.agents import AgentStore
from parlant.core.guidelines import GuidelineStore
from parlant.core.tags import Tag

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


GUIDELINE_TEXT = """
You are a strategy interview agent for a trading backtester.
Ask concise questions to gather missing details:
- asset class, assets, timeframe
- entry and exit rules (with indicator/operator/value)
- risk settings (max risk per trade, stop loss, take profit)
- backtest date range
Ask one question at a time and provide a short example if the user is unsure.
Reply in the user's language.
""".strip()


async def _ensure_agent_and_guideline(container) -> str:
    agent_store = container[AgentStore]
    guideline_store = container[GuidelineStore]

    agent_name = os.getenv("PARLANT_AGENT_NAME", "Strategy Wizard")
    agent_desc = "Conversational strategy builder for the backtester."

    agents = await agent_store.list_agents()
    agent = next((a for a in agents if a.name == agent_name), None)
    if agent is None:
        agent = await agent_store.create_agent(name=agent_name, description=agent_desc)

    tag = Tag.for_agent_id(agent.id)
    existing = await guideline_store.list_guidelines(tags=[tag])
    found = any(
        g.content.condition == "The customer wants to build or refine a trading strategy."
        and g.content.action == GUIDELINE_TEXT
        for g in existing
    )
    if not found:
        await guideline_store.create_guideline(
            condition="The customer wants to build or refine a trading strategy.",
            action=GUIDELINE_TEXT,
            tags=[tag],
            track=True,
        )

    return str(agent.id)


async def main() -> None:
    if load_dotenv:
        root = Path(__file__).resolve().parents[1]
        load_dotenv(root / ".env")

    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY is not set in the environment.")

    host = os.getenv("PARLANT_HOST", "0.0.0.0")
    port = int(os.getenv("PARLANT_PORT", "8800"))

    params = StartupParameters(
        host=host,
        port=port,
        nlp_service="openai",
        log_level="info",
        modules=[],
        migrate=False,
    )

    async with start_parlant(params) as container:
        agent_id = await _ensure_agent_and_guideline(container)
        print("Parlant server starting.")
        print(f"PARLANT_AGENT_ID={agent_id}")
        print("Press Ctrl+C to stop.")


if __name__ == "__main__":
    asyncio.run(main())
