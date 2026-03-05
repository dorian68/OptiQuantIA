from __future__ import annotations

from typing import Dict, List

import numpy as np


def run_bootstrap(trades: List[dict], initial_capital: float, samples: int = 1000, seed: int = 42) -> Dict[str, object]:
    if not trades:
        return {}

    rng = np.random.default_rng(seed)
    pnls = np.array([t["pnl"] for t in trades], dtype=float)

    final_equity = []
    max_drawdowns = []

    for _ in range(samples):
        draws = rng.choice(pnls, size=len(pnls), replace=True)
        equity_path = initial_capital + np.cumsum(draws)
        final_equity.append(equity_path[-1])

        running_max = np.maximum.accumulate(equity_path)
        drawdown = (equity_path - running_max) / running_max
        max_drawdowns.append(drawdown.min())

    final_equity = np.array(final_equity)
    max_drawdowns = np.array(max_drawdowns)

    return {
        "samples": samples,
        "finalEquity": {
            "p5": float(np.percentile(final_equity, 5)),
            "p50": float(np.percentile(final_equity, 50)),
            "p95": float(np.percentile(final_equity, 95)),
        },
        "maxDrawdownPct": {
            "p5": float(np.percentile(max_drawdowns, 5) * 100),
            "p50": float(np.percentile(max_drawdowns, 50) * 100),
            "p95": float(np.percentile(max_drawdowns, 95) * 100),
        },
    }
