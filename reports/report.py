from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


def _json_default(obj: object):
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, (np.bool_, np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return obj.isoformat()
    if isinstance(obj, (pd.Series, pd.Index)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def build_report(
    config: dict,
    performance: Dict[str, object],
    objectives: Dict[str, object],
    regime_metrics: Dict[str, object],
    trades: List[dict],
    equity_curve: pd.DataFrame,
    monte_carlo: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    return {
        "config": config,
        "performance": performance,
        "objectives": objectives,
        "regimeMetrics": regime_metrics,
        "trades": trades,
        "equityCurve": [
            {"timestamp": str(idx), "equity": float(val)}
            for idx, val in equity_curve["equity"].items()
        ],
        "monteCarlo": monte_carlo or {},
    }


def write_report(report: Dict[str, object], output_dir: Path, filename: str = "results.json") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=_json_default)
    logger.info("Wrote report to %s.", path)
    return path


def plot_equity_curve(equity_curve: pd.DataFrame, output_dir: Path, filename: str = "equity_curve.png") -> Optional[Path]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        logger.warning("matplotlib not available; skipping equity curve plot.")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename

    plt.figure(figsize=(10, 4))
    plt.plot(equity_curve.index, equity_curve["equity"], linewidth=1.5)
    plt.title("Equity Curve")
    plt.xlabel("Time")
    plt.ylabel("Equity")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    logger.info("Saved equity curve plot to %s.", path)
    return path
