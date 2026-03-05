from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from data.fetcher import load_market_data
from indicators.compute import compute_indicators
from signals.rules import generate_signals
from engine.backtest_engine import run_backtest
from metrics.performance import compute_performance, evaluate_objectives, evaluate_backtest_thresholds
from metrics.regimes import classify_regimes, compute_regime_metrics
from monte_carlo.bootstrap import run_bootstrap
from reports.report import build_report, write_report, plot_equity_curve
from utils.config import load_config, validate_config
from utils.logging_utils import setup_logging


logger = logging.getLogger(__name__)


def run_from_config(config: dict, output_dir: Path, data_dir: Path | None, plot: bool) -> dict:
    logger.info("Loading market data.")
    data_by_asset = load_market_data(config, data_dir=data_dir)
    if not data_by_asset:
        raise ValueError("No market data loaded. Check assets and data sources.")

    enriched = {}
    for asset, df in data_by_asset.items():
        logger.info("Computing indicators for %s (%d rows).", asset, len(df))
        df = compute_indicators(df, config.get("indicators", {}))
        df = generate_signals(df, config.get("rules", {}), config.get("indicators", {}))
        enriched[asset] = df

    logger.info("Running backtest on %d assets.", len(enriched))
    results = run_backtest(enriched, config)
    equity_curve = results["equity_curve"]
    trades = results["trades"]

    logger.info("Backtest complete. Trades: %d", len(trades))
    performance = compute_performance(equity_curve, trades, config)
    objectives = evaluate_objectives(performance, config)
    thresholds = evaluate_backtest_thresholds(performance, config)

    regimes = config.get("backtest", {}).get("regimes", [])
    regime_metrics = {}
    if regimes:
        first_asset = next(iter(enriched.values()))
        regime_series = classify_regimes(first_asset)
        regime_metrics = compute_regime_metrics(equity_curve, regime_series, config, regimes)

    monte_carlo = run_bootstrap(trades, results.get("initial_capital", 10000))

    report = build_report(
        config=config,
        performance=performance,
        objectives=objectives,
        regime_metrics=regime_metrics,
        trades=trades,
        equity_curve=equity_curve,
        monte_carlo=monte_carlo,
    )
    report["backtestThresholds"] = thresholds

    output_dir.mkdir(parents=True, exist_ok=True)
    write_report(report, output_dir)

    equity_curve.to_csv(output_dir / "equity_curve.csv")
    if trades:
        pd.DataFrame(trades).to_csv(output_dir / "trades.csv", index=False)

    if plot:
        plot_equity_curve(equity_curve, output_dir)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Strategy Wizard backtester")
    parser.add_argument("--config", required=True, help="Path to strategy JSON")
    parser.add_argument("--output", required=True, help="Output folder")
    parser.add_argument("--data", default=None, help="Optional CSV data folder")
    parser.add_argument("--plot", action="store_true", help="Write equity curve plot")
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    parser.add_argument("--log-file", default=None, help="Optional log file path")

    args = parser.parse_args()
    setup_logging(args.log_level, Path(args.log_file) if args.log_file else None)
    config_path = Path(args.config)
    output_dir = Path(args.output)
    data_dir = Path(args.data) if args.data else None

    if data_dir and not data_dir.is_dir():
        raise FileNotFoundError(f"Data folder not found: {data_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output path is not a directory: {output_dir}")

    config = load_config(config_path)
    validate_config(config)

    try:
        run_from_config(config, output_dir, data_dir, plot=args.plot)
    except Exception:
        logger.exception("Backtest failed.")
        raise


if __name__ == "__main__":
    main()
