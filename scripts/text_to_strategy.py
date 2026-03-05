from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.strategy_agent import build_strategy_from_text

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


def _load_text(args: argparse.Namespace) -> str:
    if args.text:
        return args.text
    if args.input:
        return Path(args.input).read_text(encoding="utf-8")
    raise ValueError("Provide --text or --input.")


def main() -> None:
    if load_dotenv:
        load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description="Convert a natural language strategy into JSON")
    parser.add_argument("--text", help="Strategy description text")
    parser.add_argument("--input", help="Path to a text file with the strategy description")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model name")
    parser.add_argument("--max-retries", type=int, default=2, help="Max repair attempts")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature")
    parser.add_argument("--include-plan", action="store_true", help="Include plan and errors in output")
    parser.add_argument("--stdout", action="store_true", help="Print JSON to stdout")
    args = parser.parse_args()

    if not args.text and not args.input:
        parser.error("Provide either --text or --input")

    text = _load_text(args)
    result = build_strategy_from_text(
        text=text,
        model=args.model,
        max_retries=args.max_retries,
        temperature=args.temperature,
    )

    if args.include_plan:
        payload = {"strategy": result.strategy, "plan": result.plan, "errors": result.errors}
    else:
        payload = result.strategy

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.stdout:
        print(json.dumps(payload, indent=2))

    if result.errors:
        print("Warnings:")
        for err in result.errors:
            print(f"- {err}")


if __name__ == "__main__":
    main()
