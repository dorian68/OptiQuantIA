from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List

import pandas as pd

logger = logging.getLogger(__name__)


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        with path.open("r", encoding="utf-8-sig") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file {path}: {exc}") from exc


def _append_error(errors: List[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def _parse_date(value: Any, label: str, errors: List[str]) -> pd.Timestamp | None:
    if not value:
        errors.append(f"Missing {label}.")
        return None
    try:
        return pd.to_datetime(value, utc=True)
    except Exception:
        errors.append(f"Invalid {label}: {value}")
        return None


def _to_float(value: Any, label: str, errors: List[str], default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        errors.append(f"{label} must be a number.")
        return default


def _to_int(value: Any, label: str, errors: List[str], default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        errors.append(f"{label} must be an integer.")
        return default


def validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object.")

    errors: List[str] = []

    market = config.get("market", {})
    assets = market.get("assets", [])
    _append_error(errors, isinstance(assets, list) and len(assets) > 0, "market.assets must be a non-empty list.")
    if isinstance(assets, list):
        for asset in assets:
            _append_error(errors, isinstance(asset, str) and asset.strip(), f"Invalid asset entry: {asset}")

    backtest = config.get("backtest", {})
    start_ts = _parse_date(backtest.get("startDate"), "backtest.startDate", errors)
    end_ts = _parse_date(backtest.get("endDate"), "backtest.endDate", errors)
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        errors.append("backtest.startDate must be before backtest.endDate.")

    risk = config.get("risk", {})
    max_risk = _to_float(risk.get("maxRiskPerTrade", 0), "risk.maxRiskPerTrade", errors)
    max_open = _to_int(risk.get("maxOpenPositions", 1), "risk.maxOpenPositions", errors, default=1)
    max_lev = _to_float(risk.get("maxLeverage", 0), "risk.maxLeverage", errors)
    stop_loss = _to_float(risk.get("stopLossValue", 0), "risk.stopLossValue", errors)
    take_profit = _to_float(risk.get("takeProfitRatio", 0), "risk.takeProfitRatio", errors)

    _append_error(errors, max_risk >= 0, "risk.maxRiskPerTrade must be >= 0.")
    _append_error(errors, max_open >= 1, "risk.maxOpenPositions must be >= 1.")
    _append_error(errors, max_lev >= 0, "risk.maxLeverage must be >= 0.")
    _append_error(errors, stop_loss >= 0, "risk.stopLossValue must be >= 0.")
    _append_error(errors, take_profit >= 0, "risk.takeProfitRatio must be >= 0.")

    rules = config.get("rules", {})
    entry_conditions = rules.get("entryConditions", [])
    exit_conditions = rules.get("exitConditions", [])
    _append_error(errors, isinstance(entry_conditions, list), "rules.entryConditions must be a list.")
    _append_error(errors, isinstance(exit_conditions, list), "rules.exitConditions must be a list.")

    commission = _to_float(backtest.get("commissionPct", 0), "backtest.commissionPct", errors)
    slippage = _to_float(backtest.get("slippagePct", 0), "backtest.slippagePct", errors)
    spread = _to_float(backtest.get("spreadBps", 0), "backtest.spreadBps", errors)
    _append_error(errors, commission >= 0, "backtest.commissionPct must be >= 0.")
    _append_error(errors, slippage >= 0, "backtest.slippagePct must be >= 0.")
    _append_error(errors, spread >= 0, "backtest.spreadBps must be >= 0.")

    if errors:
        message = "Invalid config:\n- " + "\n- ".join(errors)
        raise ValueError(message)

    logger.debug("Config validation passed.")
