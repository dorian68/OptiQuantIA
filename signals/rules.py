from __future__ import annotations

import re
from typing import Any, Dict, Iterable

import pandas as pd
import logging


logger = logging.getLogger(__name__)


_INDICATOR_PATTERN = re.compile(r"(?P<name>[A-Za-z]+)\((?P<period>\d+)\)")


def _parse_reference(token: str) -> str:
    match = _INDICATOR_PATTERN.match(token)
    if not match:
        return token

    name = match.group("name").upper()
    period = match.group("period")

    if name in {"MA", "SMA"}:
        return f"MA_{period}"
    if name == "EMA":
        return f"EMA_{period}"
    if name == "RSI":
        return f"RSI_{period}"
    if name == "ATR":
        return f"ATR_{period}"
    if name == "ADX":
        return f"ADX_{period}"
    if name in {"BBU", "BBL", "BBM"}:
        return f"{name}_{period}"

    return token


def _resolve_token(df: pd.DataFrame, token: Any) -> Any:
    if token is None:
        return None
    if isinstance(token, (int, float)):
        return float(token)

    if isinstance(token, str):
        stripped = token.strip()
        try:
            return float(stripped)
        except ValueError:
            pass

        normalized = _parse_reference(stripped)
        if normalized in df.columns:
            return df[normalized]

        if stripped in df.columns:
            return df[stripped]

        lowered = stripped.lower()
        if lowered in {"open", "high", "low", "close", "volume"}:
            return df[lowered]

    raise KeyError(f"Unable to resolve indicator/value reference: {token}")


def _crosses_above(left: pd.Series, right: pd.Series | float) -> pd.Series:
    if not isinstance(right, pd.Series):
        right = pd.Series(right, index=left.index)
    return (left > right) & (left.shift(1) <= right.shift(1))


def _crosses_below(left: pd.Series, right: pd.Series | float) -> pd.Series:
    if not isinstance(right, pd.Series):
        right = pd.Series(right, index=left.index)
    return (left < right) & (left.shift(1) >= right.shift(1))


def _build_condition(df: pd.DataFrame, condition: Dict[str, Any]) -> pd.Series:
    left = _resolve_token(df, condition.get("indicator"))
    operator = condition.get("operator", "")
    right = _resolve_token(df, condition.get("value"))

    if operator == "crosses above":
        return _crosses_above(left, right)
    if operator == "crosses below":
        return _crosses_below(left, right)
    if operator == ">":
        return left > right
    if operator == "<":
        return left < right
    if operator == "==":
        return left == right

    raise ValueError(f"Unsupported operator: {operator}")


def _combine_conditions(df: pd.DataFrame, conditions: Iterable[Dict[str, Any]]) -> pd.Series:
    conditions = list(conditions)
    if not conditions:
        return pd.Series(False, index=df.index)

    combined = _build_condition(df, conditions[0])

    for condition in conditions[1:]:
        logic = condition.get("logic", "AND").upper()
        next_condition = _build_condition(df, condition)
        if logic == "OR":
            combined = combined | next_condition
        else:
            combined = combined & next_condition

    return combined


def _apply_filters(df: pd.DataFrame, signal: pd.Series, indicators_cfg: dict | None) -> pd.Series:
    if not indicators_cfg:
        return signal

    min_volume = indicators_cfg.get("minVolume", 0)
    if min_volume and "volume" in df.columns:
        signal = signal & (df["volume"] >= min_volume)

    adx_threshold = indicators_cfg.get("adxThreshold")
    if adx_threshold is not None:
        adx_cols = [col for col in df.columns if col.startswith("ADX_")]
        if adx_cols:
            signal = signal & (df[adx_cols[0]] >= adx_threshold)

    return signal


def generate_signals(df: pd.DataFrame, rules_cfg: dict, indicators_cfg: dict | None = None) -> pd.DataFrame:
    df = df.copy()
    entry_conditions = rules_cfg.get("entryConditions", [])
    exit_conditions = rules_cfg.get("exitConditions", [])

    if not entry_conditions:
        logger.warning("No entry conditions provided; signal_entry will be all False.")
    if not exit_conditions:
        logger.warning("No exit conditions provided; signal_exit will be all False.")

    try:
        df["signal_entry"] = _apply_filters(df, _combine_conditions(df, entry_conditions), indicators_cfg)
    except Exception as exc:
        logger.error("Failed to generate entry signals: %s", exc)
        raise

    try:
        df["signal_exit"] = _apply_filters(df, _combine_conditions(df, exit_conditions), indicators_cfg)
    except Exception as exc:
        logger.error("Failed to generate exit signals: %s", exc)
        raise

    short_entry = rules_cfg.get("shortEntryConditions")
    short_exit = rules_cfg.get("shortExitConditions")
    if short_entry:
        try:
            df["signal_entry_short"] = _apply_filters(df, _combine_conditions(df, short_entry), indicators_cfg)
        except Exception as exc:
            logger.error("Failed to generate short entry signals: %s", exc)
            raise
    if short_exit:
        try:
            df["signal_exit_short"] = _apply_filters(df, _combine_conditions(df, short_exit), indicators_cfg)
        except Exception as exc:
            logger.error("Failed to generate short exit signals: %s", exc)
            raise

    return df
