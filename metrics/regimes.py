from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .performance import compute_performance


def classify_regimes(df: pd.DataFrame, window: int = 200, slope_window: int = 20) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=str)

    ma = df["close"].rolling(window, min_periods=window).mean()
    slope = ma - ma.shift(slope_window)

    bull = (df["close"] > ma) & (slope > 0)
    bear = (df["close"] < ma) & (slope < 0)

    regime = pd.Series("sideways", index=df.index)
    regime[bull] = "bull"
    regime[bear] = "bear"
    return regime


def compute_regime_metrics(
    equity_curve: pd.DataFrame,
    regime_series: pd.Series,
    config: dict,
    regimes: list[str],
) -> Dict[str, dict]:
    metrics_by_regime: Dict[str, dict] = {}
    if equity_curve.empty or regime_series.empty:
        return metrics_by_regime

    aligned = equity_curve.join(regime_series.rename("regime"), how="left").dropna()
    for regime in regimes:
        subset = aligned[aligned["regime"] == regime]
        if subset.empty:
            metrics_by_regime[regime] = {}
            continue
        metrics_by_regime[regime] = compute_performance(subset[["equity"]], [], config)

    return metrics_by_regime
