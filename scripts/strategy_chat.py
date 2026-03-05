from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.strategy_prompt import StrategyPromptSession
from utils.strategy_schema import normalize_strategy

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


def main() -> None:
    if load_dotenv:
        load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description="Interactive strategy builder")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model name")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature")
    parser.add_argument("--max-turns", type=int, default=20, help="Max conversation turns")
    parser.add_argument("--no-pedagogy", action="store_true", help="Disable pedagogic hints")
    args = parser.parse_args()

    output_path = Path(args.output)
    session = StrategyPromptSession(
        model=args.model,
        temperature=args.temperature,
        pedagogy=not args.no_pedagogy,
    )

    print("Strategy Builder Chat")
    print("Type 'exit' to quit, 'generate' to finalize when ready.")

    for _ in range(args.max_turns):
        user_text = input("you> ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("bye")
            return
        if user_text.lower() == "generate":
            strategy = session.strategy()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(strategy, indent=2), encoding="utf-8")
            print(f"saved: {output_path}")
            return

        result = session.step(user_text=user_text)

        print(f"assistant> {result.reply}")
        if result.finalize:
            print("assistant> I can generate the JSON now. Type 'generate'.")

    print("max turns reached. Type 'generate' to save or rerun the chat.")


if __name__ == "__main__":
    main()
