from __future__ import annotations

import copy
import re
from typing import Any, Dict, Iterable, List


DEFAULT_STRATEGY: Dict[str, Any] = {
    "objectives": {
        "strategyType": "trend_following",
        "targetReturn": 15,
        "maxDrawdown": 15,
        "minSharpe": 1.2,
        "riskTolerance": "medium",
    },
    "market": {
        "assetClass": "crypto",
        "assets": ["BTC/USDT"],
        "timeframe": "1h",
        "frequency": "intra-day",
    },
    "indicators": {
        "indicators": [
            {"name": "MA/EMA", "enabled": True, "params": {"fastPeriod": 20, "slowPeriod": 50}},
            {"name": "RSI", "enabled": True, "params": {"period": 14, "oversold": 30, "overbought": 70}},
            {"name": "MACD", "enabled": False, "params": {"fast": 12, "slow": 26, "signal": 9}},
            {"name": "Bollinger Bands", "enabled": False, "params": {"period": 20, "stdDev": 2}},
            {"name": "ATR", "enabled": True, "params": {"period": 14}},
            {"name": "Stochastic", "enabled": False, "params": {"kPeriod": 14, "dPeriod": 3}},
            {"name": "ADX", "enabled": False, "params": {"period": 14}},
            {"name": "VWAP", "enabled": False, "params": {}},
            {"name": "OBV", "enabled": False, "params": {}},
        ],
        "minVolume": 0,
        "adxThreshold": 25,
    },
    "rules": {
        "entryConditions": [
            {"id": "1", "indicator": "MA(20)", "operator": "crosses above", "value": "MA(50)", "logic": "AND"}
        ],
        "exitConditions": [
            {"id": "1", "indicator": "MA(20)", "operator": "crosses below", "value": "MA(50)", "logic": "AND"}
        ],
        "allowShortSelling": False,
        "allowHedging": False,
    },
    "risk": {
        "positionSizing": "fixed_percent",
        "maxRiskPerTrade": 2,
        "stopLossType": "percentage",
        "stopLossValue": 5,
        "takeProfitRatio": 2,
        "maxOpenPositions": 3,
        "maxLeverage": 1,
        "maxCorrelation": 0.7,
    },
    "backtest": {
        "startDate": "2023-01-01",
        "endDate": "2025-12-31",
        "commissionPct": 0.1,
        "slippagePct": 0.05,
        "spreadBps": 2,
        "minWinRate": 50,
        "minProfitFactor": 1.5,
        "minSortinoRatio": 1.5,
        "regimes": ["bull", "bear", "sideways"],
        "initialCapital": 10000,
    },
}


_INDICATOR_PATTERN = re.compile(r"(?P<name>[A-Za-z]+)\((?P<period>\d+)\)")


def deep_merge(base: Dict[str, Any], overrides: Dict[str, Any] | None) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    if not overrides:
        return result
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "y"}:
            return True
        if lowered in {"false", "no", "0", "n"}:
            return False
    return default


def _coerce_float(value: Any, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_int(value: Any, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_assets(market: Dict[str, Any]) -> None:
    assets = market.get("assets")
    if isinstance(assets, str):
        market["assets"] = [assets]
    elif not isinstance(assets, list):
        market["assets"] = DEFAULT_STRATEGY["market"]["assets"]

    if not market.get("assetClass"):
        inferred = "crypto" if any("/" in asset for asset in market["assets"]) else "equity"
        market["assetClass"] = inferred

    if not market.get("timeframe"):
        market["timeframe"] = DEFAULT_STRATEGY["market"]["timeframe"]
    if not market.get("frequency"):
        market["frequency"] = DEFAULT_STRATEGY["market"]["frequency"]


def _normalize_rules(rules: Dict[str, Any]) -> None:
    for key in ("entryConditions", "exitConditions", "shortEntryConditions", "shortExitConditions"):
        conditions = rules.get(key)
        if not isinstance(conditions, list):
            continue
        normalized = []
        for idx, condition in enumerate(conditions, start=1):
            if not isinstance(condition, dict):
                continue
            normalized.append(
                {
                    "id": str(condition.get("id", idx)),
                    "indicator": condition.get("indicator"),
                    "operator": condition.get("operator"),
                    "value": condition.get("value"),
                    "logic": condition.get("logic", "AND"),
                }
            )
        rules[key] = normalized

    rules["allowShortSelling"] = _coerce_bool(rules.get("allowShortSelling"), False)
    rules["allowHedging"] = _coerce_bool(rules.get("allowHedging"), False)


def _extract_period(token: Any) -> tuple[str, int] | None:
    if not isinstance(token, str):
        return None
    match = _INDICATOR_PATTERN.match(token.strip())
    if not match:
        return None
    return match.group("name").upper(), int(match.group("period"))


def _collect_indicator_periods(rules: Dict[str, Any]) -> Dict[str, List[int]]:
    collected: Dict[str, List[int]] = {
        "MA": [],
        "SMA": [],
        "EMA": [],
        "RSI": [],
        "ATR": [],
        "ADX": [],
        "BBU": [],
        "BBL": [],
        "BBM": [],
    }
    for key in ("entryConditions", "exitConditions", "shortEntryConditions", "shortExitConditions"):
        conditions = rules.get(key, [])
        if not isinstance(conditions, list):
            continue
        for condition in conditions:
            if not isinstance(condition, dict):
                continue
            for field in ("indicator", "value"):
                token = condition.get(field)
                parsed = _extract_period(token)
                if parsed:
                    name, period = parsed
                    if name in collected:
                        collected[name].append(period)
    return collected


def _indicator_key(indicator: Dict[str, Any]) -> tuple[str, tuple[tuple[str, Any], ...]]:
    name = str(indicator.get("name", "")).lower()
    params = indicator.get("params", {})
    if not isinstance(params, dict):
        params = {}
    return name, tuple(sorted(params.items()))


def _ensure_indicator(indicators: List[Dict[str, Any]], name: str, params: Dict[str, Any]) -> None:
    desired_key = (name.lower(), tuple(sorted(params.items())))
    existing = {_indicator_key(ind) for ind in indicators}
    if desired_key in existing:
        return
    indicators.append({"name": name, "enabled": True, "params": params})


def _build_ma_ema_entries(periods: List[int]) -> List[Dict[str, Any]]:
    unique = sorted({p for p in periods if p > 0})
    if not unique:
        return []
    if len(unique) == 1:
        fast = unique[0]
        slow = max(fast * 2, 50)
        return [{"name": "MA/EMA", "params": {"fastPeriod": fast, "slowPeriod": slow}}]

    entries: List[Dict[str, Any]] = []
    for left, right in zip(unique, unique[1:]):
        entries.append({"name": "MA/EMA", "params": {"fastPeriod": left, "slowPeriod": right}})
    return entries


def _normalize_indicators(indicators_cfg: Dict[str, Any], rules: Dict[str, Any]) -> None:
    indicators = indicators_cfg.get("indicators")
    if not isinstance(indicators, list):
        indicators = []
    indicators_cfg["indicators"] = indicators

    collected = _collect_indicator_periods(rules)

    ma_periods = collected.get("MA", []) + collected.get("SMA", []) + collected.get("EMA", [])
    for entry in _build_ma_ema_entries(ma_periods):
        _ensure_indicator(indicators, entry["name"], entry["params"])

    for period in sorted(set(collected.get("RSI", []))):
        _ensure_indicator(indicators, "RSI", {"period": period, "oversold": 30, "overbought": 70})

    for period in sorted(set(collected.get("ATR", []))):
        _ensure_indicator(indicators, "ATR", {"period": period})

    for period in sorted(set(collected.get("ADX", []))):
        _ensure_indicator(indicators, "ADX", {"period": period})

    bb_periods = set(collected.get("BBU", []) + collected.get("BBL", []) + collected.get("BBM", []))
    for period in sorted(bb_periods):
        _ensure_indicator(indicators, "Bollinger Bands", {"period": period, "stdDev": 2})


def _normalize_risk(risk: Dict[str, Any]) -> None:
    risk["maxRiskPerTrade"] = _coerce_float(risk.get("maxRiskPerTrade"), 2)
    risk["stopLossValue"] = _coerce_float(risk.get("stopLossValue"), 5)
    risk["takeProfitRatio"] = _coerce_float(risk.get("takeProfitRatio"), 2)
    risk["maxOpenPositions"] = _coerce_int(risk.get("maxOpenPositions"), 3)
    risk["maxLeverage"] = _coerce_float(risk.get("maxLeverage"), 1)
    risk["maxCorrelation"] = _coerce_float(risk.get("maxCorrelation"), 0.7)


def _normalize_backtest(backtest: Dict[str, Any]) -> None:
    backtest["commissionPct"] = _coerce_float(backtest.get("commissionPct"), 0.1)
    backtest["slippagePct"] = _coerce_float(backtest.get("slippagePct"), 0.05)
    backtest["spreadBps"] = _coerce_float(backtest.get("spreadBps"), 2)
    backtest["initialCapital"] = _coerce_float(backtest.get("initialCapital"), 10000)


def normalize_strategy(candidate: Dict[str, Any] | None) -> Dict[str, Any]:
    merged = deep_merge(DEFAULT_STRATEGY, candidate or {})

    market = merged.get("market", {})
    if not isinstance(market, dict):
        market = copy.deepcopy(DEFAULT_STRATEGY["market"])
        merged["market"] = market
    _normalize_assets(market)

    rules = merged.get("rules", {})
    if not isinstance(rules, dict):
        rules = copy.deepcopy(DEFAULT_STRATEGY["rules"])
        merged["rules"] = rules
    _normalize_rules(rules)

    indicators_cfg = merged.get("indicators", {})
    if not isinstance(indicators_cfg, dict):
        indicators_cfg = copy.deepcopy(DEFAULT_STRATEGY["indicators"])
        merged["indicators"] = indicators_cfg
    _normalize_indicators(indicators_cfg, rules)

    risk = merged.get("risk", {})
    if not isinstance(risk, dict):
        risk = copy.deepcopy(DEFAULT_STRATEGY["risk"])
        merged["risk"] = risk
    _normalize_risk(risk)

    backtest = merged.get("backtest", {})
    if not isinstance(backtest, dict):
        backtest = copy.deepcopy(DEFAULT_STRATEGY["backtest"])
        merged["backtest"] = backtest
    _normalize_backtest(backtest)

    return merged
