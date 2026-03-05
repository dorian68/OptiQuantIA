from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import logging


logger = logging.getLogger(__name__)


_TIMEFRAME_YF_MAP = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1h": "60m",
    "4h": "60m",
    "1d": "1d",
    "1w": "1wk",
}

_TIMEFRAME_ALIASES = {
    "1min": "1m",
    "5min": "5m",
    "15min": "15m",
    "30min": "30m",
    "60min": "1h",
    "1hr": "1h",
    "1hour": "1h",
    "4hr": "4h",
    "1wk": "1w",
}


def _normalize_timeframe(timeframe: str) -> str:
    if not timeframe:
        return "1d"
    tf = timeframe.strip().lower()
    if tf in _TIMEFRAME_ALIASES:
        return _TIMEFRAME_ALIASES[tf]
    if tf.endswith("min") and tf[:-3].isdigit():
        return f"{tf[:-3]}m"
    return tf


def _parse_date(value: str) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True)


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = df.copy()
    if "timestamp" not in df.columns:
        df = df.reset_index()

    rename_map = {
        "Date": "timestamp",
        "Datetime": "timestamp",
        "date": "timestamp",
        "datetime": "timestamp",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "close",
        "Volume": "volume",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
    }
    df = df.rename(columns=rename_map)

    if "timestamp" not in df.columns:
        raise ValueError("OHLCV data must include a timestamp column or datetime index.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp")

    required = ["open", "high", "low", "close"]
    missing_required = [col for col in required if col not in df.columns]
    if missing_required:
        raise ValueError(f"OHLCV data missing required columns: {missing_required}")

    if "volume" not in df.columns:
        logger.warning("OHLCV data missing volume column; filling with zeros.")
        df["volume"] = 0.0

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[["open", "high", "low", "close", "volume"]]
    df = df.sort_index()
    if df.index.has_duplicates:
        logger.warning("Duplicate timestamps detected; keeping last occurrence.")
        df = df[~df.index.duplicated(keep="last")]
    return df


def _load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return _normalize_ohlcv(df)


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return df
    o = df["open"].resample(rule).first()
    h = df["high"].resample(rule).max()
    l = df["low"].resample(rule).min()
    c = df["close"].resample(rule).last()
    v = df["volume"].resample(rule).sum()
    out = pd.concat([o, h, l, c, v], axis=1)
    out.columns = ["open", "high", "low", "close", "volume"]
    return out.dropna()


def _fetch_yfinance(symbol: str, start: str, end: str, timeframe: str) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is required for equities/forex data.") from exc

    interval = _TIMEFRAME_YF_MAP.get(timeframe, "1d")
    logger.info("Fetching %s from yfinance (%s to %s, %s).", symbol, start, end, interval)
    df = yf.download(symbol, start=start, end=end, interval=interval, auto_adjust=False, progress=False)
    df = _normalize_ohlcv(df)

    if timeframe == "4h":
        df = _resample_ohlcv(df, "4H")

    return df


def _fetch_ccxt(symbol: str, start: str, end: str, timeframe: str, exchange_id: str = "binance") -> pd.DataFrame:
    try:
        import ccxt
    except ImportError as exc:
        raise ImportError("ccxt is required for crypto data.") from exc

    exchange_cls = getattr(ccxt, exchange_id)
    exchange = exchange_cls({"enableRateLimit": True})
    if exchange.timeframes and timeframe not in exchange.timeframes:
        supported = ", ".join(sorted(exchange.timeframes.keys()))
        raise ValueError(f"Unsupported timeframe '{timeframe}' for {exchange_id}. Supported: {supported}")

    since = int(_parse_date(start).timestamp() * 1000)
    end_ms = int(_parse_date(end).timestamp() * 1000)
    all_rows = []
    limit = 1000

    logger.info("Fetching %s from %s (%s to %s, %s).", symbol, exchange_id, start, end, timeframe)
    while since < end_ms:
        rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        if not rows:
            break
        all_rows.extend(rows)
        since = rows[-1][0] + 1
        time.sleep(exchange.rateLimit / 1000)

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp")
    return _normalize_ohlcv(df)


def _resolve_csv_path(asset: str, data_dir: Optional[Path]) -> Optional[Path]:
    candidate = Path(asset)
    if candidate.is_file():
        return candidate

    if data_dir:
        candidate = data_dir / asset
        if candidate.is_file():
            return candidate

    return None


def load_market_data(config: dict, data_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    market = config.get("market", {})
    assets = market.get("assets", [])
    asset_class = market.get("assetClass", "")
    raw_timeframe = market.get("timeframe", "1d")
    timeframe = _normalize_timeframe(raw_timeframe)
    if timeframe != str(raw_timeframe).strip().lower():
        logger.warning("Normalized timeframe '%s' -> '%s'.", raw_timeframe, timeframe)

    start = config.get("backtest", {}).get("startDate")
    end = config.get("backtest", {}).get("endDate")

    if not start or not end:
        raise ValueError("backtest.startDate and backtest.endDate are required.")
    if not assets:
        raise ValueError("market.assets must contain at least one asset.")

    data_by_asset: Dict[str, pd.DataFrame] = {}
    for asset in assets:
        csv_path = _resolve_csv_path(asset, data_dir)
        if csv_path:
            logger.info("Loading %s from CSV %s.", asset, csv_path)
            df = _load_csv(csv_path)
            if df.empty:
                raise ValueError(f"No data loaded for {asset} from {csv_path}")
            data_by_asset[asset] = df
            continue

        if asset_class == "crypto":
            df = _fetch_ccxt(asset, start, end, timeframe)
        else:
            df = _fetch_yfinance(asset, start, end, timeframe)

        if df.empty:
            raise ValueError(f"No data returned for {asset} ({asset_class or 'market'}).")
        data_by_asset[asset] = df

    logger.info("Loaded market data for %d assets.", len(data_by_asset))
    return data_by_asset
