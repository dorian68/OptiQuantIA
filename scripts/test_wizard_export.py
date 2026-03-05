from __future__ import annotations

import json
from pathlib import Path

from backtest import run_from_config


def main() -> None:
    config_path = Path("config/strategy_example.json")
    if not config_path.exists():
        raise FileNotFoundError("strategy_example.json not found")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = Path("reports/test_run")
    run_from_config(config, output_dir, data_dir=None, plot=False)
    print(f"Wizard export test completed. Results in {output_dir}")


if __name__ == "__main__":
    main()
