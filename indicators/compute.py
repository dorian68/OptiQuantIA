from __future__ import annotations

import logging
import pandas as pd

from utils.gpu import get_cupy, gpu_available


try:
    import pandas_ta as pta
    _HAS_PTA = True
except Exception:
    pta = None
    _HAS_PTA = False


logger = logging.getLogger(__name__)
_WARNED_PTA = False


def _sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def _rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _macd(series: pd.Series, fast: int, slow: int, signal: int):
    fast_ema = _ema(series, fast)
    slow_ema = _ema(series, slow)
    macd = fast_ema - slow_ema
    macd_signal = _ema(macd, signal)
    macd_hist = macd - macd_signal
    return macd, macd_signal, macd_hist


def _bollinger(series: pd.Series, period: int, std_dev: float):
    mid = _sma(series, period)
    std = series.rolling(period, min_periods=period).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return lower, mid, upper


def _true_range(df: pd.DataFrame) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    tr = _true_range(df)
    return tr.rolling(period, min_periods=period).mean()


def _stochastic(df: pd.DataFrame, k_period: int, d_period: int):
    low_min = df["low"].rolling(k_period, min_periods=k_period).min()
    high_max = df["high"].rolling(k_period, min_periods=k_period).max()
    k = 100 * (df["close"] - low_min) / (high_max - low_min)
    d = k.rolling(d_period, min_periods=d_period).mean()
    return k, d


def _adx(df: pd.DataFrame, period: int) -> pd.Series:
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    tr = _true_range(df)
    atr = tr.rolling(period, min_periods=period).mean()

    plus_di = 100 * (plus_dm.rolling(period, min_periods=period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period, min_periods=period).mean() / atr)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, pd.NA)

    adx = dx.rolling(period, min_periods=period).mean()
    return adx


def _vwap(df: pd.DataFrame) -> pd.Series:
    typical = (df["high"] + df["low"] + df["close"]) / 3
    cumulative = (typical * df["volume"]).cumsum()
    volume = df["volume"].cumsum().replace(0, pd.NA)
    return cumulative / volume


def _obv(df: pd.DataFrame) -> pd.Series:
    direction = df["close"].diff().fillna(0).apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    return (direction * df["volume"]).cumsum()


def _cp_rolling_mean(cp, x, window: int):
    if window <= 1:
        return x.astype(cp.float64)
    x = x.astype(cp.float64)
    isnan = cp.isnan(x)
    x_filled = cp.where(isnan, 0.0, x)
    cumsum = cp.cumsum(x_filled)
    cumsum = cp.concatenate([cp.zeros(1, dtype=cp.float64), cumsum])
    counts = cp.cumsum(~isnan)
    counts = cp.concatenate([cp.zeros(1, dtype=cp.int64), counts])
    window_sum = cumsum[window:] - cumsum[:-window]
    window_count = counts[window:] - counts[:-window]
    out = window_sum / window_count
    out = cp.where(window_count < window, cp.nan, out)
    pad = cp.full(window - 1, cp.nan, dtype=cp.float64)
    return cp.concatenate([pad, out])


def _cp_rolling_std(cp, x, window: int):
    mean = _cp_rolling_mean(cp, x, window)
    mean_sq = _cp_rolling_mean(cp, x * x, window)
    var = mean_sq - mean * mean
    var = cp.maximum(var, 0.0)
    return cp.sqrt(var)


def _cp_diff(cp, x):
    diff = cp.empty_like(x, dtype=cp.float64)
    diff[0] = cp.nan
    diff[1:] = x[1:] - x[:-1]
    return diff


def _cp_ema(cp, x, span: int):
    try:
        from cupyx.scipy.signal import lfilter
    except Exception:
        return None
    alpha = 2 / (span + 1)
    b = cp.asarray([alpha], dtype=cp.float64)
    a = cp.asarray([1, -(1 - alpha)], dtype=cp.float64)
    y = lfilter(b, a, x.astype(cp.float64))
    if span > 1:
        y[: span - 1] = cp.nan
    return y


def _cp_rsi(cp, close, period: int):
    delta = _cp_diff(cp, close)
    gain = cp.where(delta > 0, delta, 0.0)
    loss = cp.where(delta < 0, -delta, 0.0)
    avg_gain = _cp_rolling_mean(cp, gain, period)
    avg_loss = _cp_rolling_mean(cp, loss, period)
    rs = avg_gain / cp.where(avg_loss == 0, cp.nan, avg_loss)
    return 100 - (100 / (1 + rs))


def _cp_true_range(cp, high, low, close):
    prev_close = cp.empty_like(close, dtype=cp.float64)
    prev_close[0] = cp.nan
    prev_close[1:] = close[:-1]
    tr1 = high - low
    tr2 = cp.abs(high - prev_close)
    tr3 = cp.abs(low - prev_close)
    return cp.maximum(cp.maximum(tr1, tr2), tr3)


def _cp_atr(cp, high, low, close, period: int):
    tr = _cp_true_range(cp, high, low, close)
    return _cp_rolling_mean(cp, tr, period)


def _cp_bollinger(cp, close, period: int, std_dev: float):
    mid = _cp_rolling_mean(cp, close, period)
    std = _cp_rolling_std(cp, close, period)
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return lower, mid, upper


def _cp_macd(cp, close, fast: int, slow: int, signal: int):
    fast_ema = _cp_ema(cp, close, fast)
    slow_ema = _cp_ema(cp, close, slow)
    if fast_ema is None or slow_ema is None:
        return None
    macd = fast_ema - slow_ema
    macd_signal = _cp_ema(cp, macd, signal)
    if macd_signal is None:
        return None
    macd_hist = macd - macd_signal
    return macd, macd_signal, macd_hist


def _cp_vwap(cp, high, low, close, volume):
    typical = (high + low + close) / 3
    cumulative = cp.cumsum(typical * volume)
    vol = cp.cumsum(volume)
    return cumulative / cp.where(vol == 0, cp.nan, vol)


def _cp_obv(cp, close, volume):
    diff = _cp_diff(cp, close)
    direction = cp.where(diff > 0, 1.0, cp.where(diff < 0, -1.0, 0.0))
    return cp.cumsum(direction * volume)


def _cp_adx(cp, high, low, close, period: int):
    up_move = _cp_diff(cp, high)
    down_move = -_cp_diff(cp, low)
    plus_dm = cp.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = cp.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = _cp_atr(cp, high, low, close, period)
    plus_di = 100 * (_cp_rolling_mean(cp, plus_dm, period) / atr)
    minus_di = 100 * (_cp_rolling_mean(cp, minus_dm, period) / atr)
    dx = 100 * cp.abs(plus_di - minus_di) / cp.where((plus_di + minus_di) == 0, cp.nan, (plus_di + minus_di))
    return _cp_rolling_mean(cp, dx, period)


def _compute_with_pandas_ta(df: pd.DataFrame, indicator: dict) -> None:
    name = indicator.get("name", "").lower()
    params = indicator.get("params", {})

    if name in {"ma/ema", "ma", "ema"}:
        fast = int(params.get("fastPeriod", 20))
        slow = int(params.get("slowPeriod", 50))
        df.ta.sma(length=fast, append=True, col_names=(f"MA_{fast}",))
        df.ta.sma(length=slow, append=True, col_names=(f"MA_{slow}",))
        df.ta.ema(length=fast, append=True, col_names=(f"EMA_{fast}",))
        df.ta.ema(length=slow, append=True, col_names=(f"EMA_{slow}",))
        return

    if name == "rsi":
        period = int(params.get("period", 14))
        df.ta.rsi(length=period, append=True, col_names=(f"RSI_{period}",))
        return

    if name == "macd":
        fast = int(params.get("fast", 12))
        slow = int(params.get("slow", 26))
        signal = int(params.get("signal", 9))
        macd_df = df.ta.macd(fast=fast, slow=slow, signal=signal)
        if macd_df is not None:
            df[f"MACD_{fast}_{slow}"] = macd_df.iloc[:, 0]
            df[f"MACD_SIGNAL_{fast}_{slow}"] = macd_df.iloc[:, 1]
            df[f"MACD_HIST_{fast}_{slow}"] = macd_df.iloc[:, 2]
        return

    if name == "bollinger bands":
        period = int(params.get("period", 20))
        std_dev = float(params.get("stdDev", 2))
        bb = df.ta.bbands(length=period, std=std_dev)
        if bb is not None:
            df[f"BBL_{period}"] = bb.iloc[:, 0]
            df[f"BBM_{period}"] = bb.iloc[:, 1]
            df[f"BBU_{period}"] = bb.iloc[:, 2]
        return

    if name == "atr":
        period = int(params.get("period", 14))
        df.ta.atr(length=period, append=True, col_names=(f"ATR_{period}",))
        return

    if name == "stochastic":
        k = int(params.get("kPeriod", 14))
        d = int(params.get("dPeriod", 3))
        stoch = df.ta.stoch(k=k, d=d)
        if stoch is not None:
            df[f"STOCH_K_{k}"] = stoch.iloc[:, 0]
            df[f"STOCH_D_{d}"] = stoch.iloc[:, 1]
        return

    if name == "adx":
        period = int(params.get("period", 14))
        df.ta.adx(length=period, append=True, col_names=(f"ADX_{period}", f"DMP_{period}", f"DMN_{period}"))
        return

    if name == "vwap":
        df["VWAP"] = df.ta.vwap()
        return

    if name == "obv":
        df["OBV"] = df.ta.obv()
        return


def compute_indicators(df: pd.DataFrame, indicators_cfg: dict) -> pd.DataFrame:
    global _WARNED_PTA
    df = df.copy()
    indicators = indicators_cfg.get("indicators", [])

    for indicator in indicators:
        if not indicator.get("enabled"):
            continue

        if _HAS_PTA:
            _compute_with_pandas_ta(df, indicator)
            continue
        if not _WARNED_PTA:
            logger.warning("pandas_ta not available; using internal indicator implementations.")
            _WARNED_PTA = True

        name = indicator.get("name", "").lower()
        params = indicator.get("params", {})

        if name in {"ma/ema", "ma", "ema"}:
            fast = int(params.get("fastPeriod", 20))
            slow = int(params.get("slowPeriod", 50))
            df[f"MA_{fast}"] = _sma(df["close"], fast)
            df[f"MA_{slow}"] = _sma(df["close"], slow)
            df[f"EMA_{fast}"] = _ema(df["close"], fast)
            df[f"EMA_{slow}"] = _ema(df["close"], slow)
        elif name == "rsi":
            period = int(params.get("period", 14))
            df[f"RSI_{period}"] = _rsi(df["close"], period)
        elif name == "macd":
            fast = int(params.get("fast", 12))
            slow = int(params.get("slow", 26))
            signal = int(params.get("signal", 9))
            macd, macd_signal, macd_hist = _macd(df["close"], fast, slow, signal)
            df[f"MACD_{fast}_{slow}"] = macd
            df[f"MACD_SIGNAL_{fast}_{slow}"] = macd_signal
            df[f"MACD_HIST_{fast}_{slow}"] = macd_hist
        elif name == "bollinger bands":
            period = int(params.get("period", 20))
            std_dev = float(params.get("stdDev", 2))
            lower, mid, upper = _bollinger(df["close"], period, std_dev)
            df[f"BBL_{period}"] = lower
            df[f"BBM_{period}"] = mid
            df[f"BBU_{period}"] = upper
        elif name == "atr":
            period = int(params.get("period", 14))
            df[f"ATR_{period}"] = _atr(df, period)
        elif name == "stochastic":
            k = int(params.get("kPeriod", 14))
            d = int(params.get("dPeriod", 3))
            k_vals, d_vals = _stochastic(df, k, d)
            df[f"STOCH_K_{k}"] = k_vals
            df[f"STOCH_D_{d}"] = d_vals
        elif name == "adx":
            period = int(params.get("period", 14))
            df[f"ADX_{period}"] = _adx(df, period)
        elif name == "vwap":
            df["VWAP"] = _vwap(df)
        elif name == "obv":
            df["OBV"] = _obv(df)
        else:
            logger.warning("Unknown indicator name: %s", name)

    return df
