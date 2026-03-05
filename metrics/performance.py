from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


_PERIODS_PER_YEAR = {
    "1m": 525600,
    "5m": 105120,
    "15m": 35040,
    "1h": 8760,
    "4h": 2190,
    "1d": 252,
    "1w": 52,
}


def _max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max.replace(0, np.nan)
    return float(drawdown.min() * 100)


def _sharpe_ratio(returns: pd.Series, periods_per_year: int) -> float:
    if returns.empty:
        return 0.0
    std = returns.std()
    if std == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / std)


def _sortino_ratio(returns: pd.Series, periods_per_year: int) -> float:
    if returns.empty:
        return 0.0
    downside = returns[returns < 0]
    std = downside.std()
    if std == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / std)


def _profit_factor(trades: List[dict]) -> float:
    wins = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    losses = abs(sum(t["pnl"] for t in trades if t["pnl"] < 0))
    if losses == 0:
        return float("inf") if wins > 0 else 0.0
    return wins / losses


def _win_rate(trades: List[dict]) -> float:
    if not trades:
        return 0.0
    wins = len([t for t in trades if t["pnl"] > 0])
    return wins / len(trades) * 100


def _avg_duration(trades: List[dict]) -> float:
    if not trades:
        return 0.0
    return float(np.mean([t.get("duration_bars", 0) for t in trades]))


def compute_performance(equity_df: pd.DataFrame, trades: List[dict], config: dict) -> Dict[str, object]:
    if equity_df.empty:
        return {}

    timeframe = config.get("market", {}).get("timeframe", "1d")
    periods_per_year = _PERIODS_PER_YEAR.get(timeframe, 252)

    equity = equity_df["equity"]
    returns = equity.pct_change().dropna()

    total_return = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    years = max(len(returns) / periods_per_year, 1e-9)
    annualized_return = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1

    max_dd = _max_drawdown(equity)
    sharpe = _sharpe_ratio(returns, periods_per_year)
    sortino = _sortino_ratio(returns, periods_per_year)
    profit_factor = _profit_factor(trades)
    win_rate = _win_rate(trades)
    avg_duration = _avg_duration(trades)
    calmar = (annualized_return * 100) / abs(max_dd) if max_dd != 0 else 0.0

    return {
        "totalReturnPct": total_return,
        "annualizedReturnPct": annualized_return * 100,
        "maxDrawdownPct": max_dd,
        "sharpeRatio": sharpe,
        "sortinoRatio": sortino,
        "profitFactor": profit_factor,
        "winRatePct": win_rate,
        "numTrades": len(trades),
        "avgTradeDurationBars": avg_duration,
        "calmarRatio": calmar,
    }


def evaluate_objectives(perf: Dict[str, float], config: dict) -> Dict[str, object]:
    objectives = config.get("objectives", {})
    target_return = objectives.get("targetReturn", 0)
    max_drawdown = objectives.get("maxDrawdown", 0)
    min_sharpe = objectives.get("minSharpe", 0)

    actual_drawdown = abs(perf.get("maxDrawdownPct", 0))

    return {
        "targetReturnPct": target_return,
        "maxDrawdownPct": max_drawdown,
        "minSharpe": min_sharpe,
        "passTargetReturn": perf.get("annualizedReturnPct", 0) >= target_return,
        "passMaxDrawdown": actual_drawdown <= max_drawdown,
        "passSharpe": perf.get("sharpeRatio", 0) >= min_sharpe,
    }


def evaluate_backtest_thresholds(perf: Dict[str, float], config: dict) -> Dict[str, object]:
    backtest = config.get("backtest", {})
    min_win_rate = backtest.get("minWinRate", 0)
    min_profit_factor = backtest.get("minProfitFactor", 0)
    min_sortino = backtest.get("minSortinoRatio", 0)

    return {
        "minWinRatePct": min_win_rate,
        "minProfitFactor": min_profit_factor,
        "minSortinoRatio": min_sortino,
        "passWinRate": perf.get("winRatePct", 0) >= min_win_rate,
        "passProfitFactor": perf.get("profitFactor", 0) >= min_profit_factor,
        "passSortino": perf.get("sortinoRatio", 0) >= min_sortino,
    }
