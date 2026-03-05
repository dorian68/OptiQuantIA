from __future__ import annotations

from dataclasses import dataclass, asdict
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


@dataclass
class Position:
    asset: str
    side: str
    size: float
    entry_price: float
    entry_time: pd.Timestamp
    stop_price: float
    take_price: float
    entry_commission: float


@dataclass
class Trade:
    asset: str
    side: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    return_pct: float
    duration_bars: int
    reason: str


def _apply_execution_price(price: float, side: str, is_entry: bool, slippage_pct: float, spread_bps: float) -> float:
    spread = spread_bps / 10000 / 2

    if side == "long":
        if is_entry:
            price *= 1 + spread
            price *= 1 + slippage_pct
        else:
            price *= 1 - spread
            price *= 1 - slippage_pct
    else:
        if is_entry:
            price *= 1 - spread
            price *= 1 - slippage_pct
        else:
            price *= 1 + spread
            price *= 1 + slippage_pct

    return price


def _compute_stop_take(entry_price: float, side: str, risk_cfg: dict, atr: Optional[float]) -> tuple[float, float, float]:
    stop_type = risk_cfg.get("stopLossType", "percentage")
    stop_value = float(risk_cfg.get("stopLossValue", 0))
    take_ratio = float(risk_cfg.get("takeProfitRatio", 1))

    if stop_type == "atr_multiple" and atr is not None and atr > 0:
        stop_distance = atr * stop_value
    else:
        stop_distance = entry_price * stop_value / 100

    if side == "long":
        stop_price = entry_price - stop_distance
        take_price = entry_price + stop_distance * take_ratio
    else:
        stop_price = entry_price + stop_distance
        take_price = entry_price - stop_distance * take_ratio

    return stop_price, take_price, stop_distance


def _compute_kelly_fraction(trades: List[Trade]) -> float:
    if not trades:
        return 0.0

    pnls = np.array([t.pnl for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]

    if len(wins) == 0 or len(losses) == 0:
        return 0.0

    win_rate = len(wins) / len(pnls)
    avg_win = wins.mean()
    avg_loss = abs(losses.mean())
    if avg_loss == 0:
        return 0.0

    edge = win_rate - (1 - win_rate) / (avg_win / avg_loss)
    return max(0.0, edge)


def _compute_position_size(
    equity: float,
    price: float,
    stop_distance: float,
    vol: float,
    atr: float,
    method: str,
    max_risk_pct: float,
    trades: List[Trade],
) -> float:
    risk_amount = equity * (max_risk_pct / 100)
    if risk_amount <= 0 or price <= 0:
        return 0.0

    if method == "volatility_based" and vol > 0:
        return risk_amount / (vol * price)

    if method == "atr_based" and atr > 0:
        return risk_amount / stop_distance if stop_distance > 0 else risk_amount / atr

    if method == "kelly_criterion":
        kelly_fraction = _compute_kelly_fraction(trades)
        kelly_fraction = min(kelly_fraction, max_risk_pct / 100)
        return (equity * kelly_fraction) / price

    return risk_amount / stop_distance if stop_distance > 0 else risk_amount / price


def _correlation_ok(asset: str, data_by_asset: Dict[str, pd.DataFrame], open_positions: List[Position], max_corr: float) -> bool:
    if max_corr is None or max_corr <= 0 or not open_positions:
        return True

    target_returns = data_by_asset[asset].get("returns")
    if target_returns is None:
        return True

    for position in open_positions:
        if position.asset == asset:
            continue
        compare_returns = data_by_asset[position.asset].get("returns")
        if compare_returns is None:
            continue
        aligned = pd.concat([target_returns, compare_returns], axis=1).dropna()
        if len(aligned) < 20:
            continue
        corr = aligned.iloc[-50:].corr().iloc[0, 1]
        if corr > max_corr:
            return False

    return True


def _get_price_at(df: pd.DataFrame, ts: pd.Timestamp) -> Optional[float]:
    if ts in df.index:
        return float(df.loc[ts, "close"])
    prior = df.loc[:ts]
    if prior.empty:
        return None
    return float(prior.iloc[-1]["close"])


def _get_signal_series(df: pd.DataFrame, column: str) -> pd.Series:
    series = df.get(column)
    if isinstance(series, pd.Series):
        return series
    return pd.Series(False, index=df.index)


def run_backtest(data_by_asset: Dict[str, pd.DataFrame], config: dict) -> Dict[str, object]:
    if not data_by_asset:
        raise ValueError("No market data supplied to backtest.")

    risk_cfg = config.get("risk", {})
    rules_cfg = config.get("rules", {})
    backtest_cfg = config.get("backtest", {})

    commission_pct = float(backtest_cfg.get("commissionPct", 0)) / 100
    slippage_pct = float(backtest_cfg.get("slippagePct", 0)) / 100
    spread_bps = float(backtest_cfg.get("spreadBps", 0))

    allow_short = bool(rules_cfg.get("allowShortSelling", False))
    allow_hedging = bool(rules_cfg.get("allowHedging", False))

    max_open_positions = int(risk_cfg.get("maxOpenPositions", 1))
    max_leverage = float(risk_cfg.get("maxLeverage", 1))
    max_corr = float(risk_cfg.get("maxCorrelation", 0.0))

    initial_capital = float(backtest_cfg.get("initialCapital", 10000))
    cash = initial_capital

    prepared = {}
    for asset, df in data_by_asset.items():
        if df.empty:
            raise ValueError(f"No rows available for asset {asset}.")
        required_cols = {"open", "high", "low", "close"}
        missing = required_cols.difference(df.columns)
        if missing:
            raise ValueError(f"Asset {asset} missing required columns: {sorted(missing)}")
        local = df.copy()
        local["returns"] = local["close"].pct_change()
        local["entry_exec"] = _get_signal_series(local, "signal_entry").shift(1).fillna(False)
        local["exit_exec"] = _get_signal_series(local, "signal_exit").shift(1).fillna(False)
        local["entry_exec_short"] = _get_signal_series(local, "signal_entry_short").shift(1).fillna(False)
        local["exit_exec_short"] = _get_signal_series(local, "signal_exit_short").shift(1).fillna(False)
        prepared[asset] = local

    all_index = sorted({ts for df in prepared.values() for ts in df.index})
    if not all_index:
        raise ValueError("No timestamps available after preparing market data.")

    open_positions: List[Position] = []
    trades: List[Trade] = []
    equity_curve = []

    logger.info("Starting backtest loop over %d timestamps.", len(all_index))
    for ts in all_index:
        # Process exits and stops
        for position in list(open_positions):
            df = prepared[position.asset]
            if ts not in df.index:
                continue

            row = df.loc[ts]
            exit_price = None
            reason = None

            if position.side == "long":
                if row["low"] <= position.stop_price:
                    exit_price = position.stop_price
                    reason = "stop_loss"
                elif row["high"] >= position.take_price:
                    exit_price = position.take_price
                    reason = "take_profit"
            else:
                if row["high"] >= position.stop_price:
                    exit_price = position.stop_price
                    reason = "stop_loss"
                elif row["low"] <= position.take_price:
                    exit_price = position.take_price
                    reason = "take_profit"

            if exit_price is None:
                if position.side == "short":
                    exit_signal = bool(row.get("exit_exec_short", False))
                else:
                    exit_signal = bool(row.get("exit_exec", False))

                if exit_signal:
                    exit_price = row["open"]
                    reason = "signal_exit"

            if exit_price is None:
                continue

            exit_price = _apply_execution_price(exit_price, position.side, False, slippage_pct, spread_bps)
            exit_notional = exit_price * position.size
            exit_commission = exit_notional * commission_pct

            if position.side == "long":
                cash += exit_notional - exit_commission
                pnl = (exit_price - position.entry_price) * position.size - position.entry_commission - exit_commission
            else:
                cash -= exit_notional + exit_commission
                pnl = (position.entry_price - exit_price) * position.size - position.entry_commission - exit_commission

            duration_bars = int(df.index.get_loc(ts) - df.index.get_loc(position.entry_time))
            trade = Trade(
                asset=position.asset,
                side=position.side,
                entry_time=str(position.entry_time),
                exit_time=str(ts),
                entry_price=position.entry_price,
                exit_price=exit_price,
                size=position.size,
                pnl=pnl,
                return_pct=(pnl / (position.entry_price * position.size)) * 100 if position.entry_price > 0 else 0.0,
                duration_bars=duration_bars,
                reason=reason or "exit",
            )
            trades.append(trade)
            open_positions.remove(position)

        # Process entries
        for asset, df in prepared.items():
            if ts not in df.index:
                continue

            if len(open_positions) >= max_open_positions:
                break

            row = df.loc[ts]
            entry_long = bool(row.get("entry_exec", False))
            entry_short = bool(row.get("entry_exec_short", False))

            if not entry_long and not entry_short:
                continue

            if entry_short and not allow_short and not entry_long:
                continue

            if any(pos.asset == asset for pos in open_positions) and not allow_hedging:
                continue

            if entry_long:
                side = "long"
            else:
                side = "short"

            if side == "short" and not allow_short:
                continue

            if not _correlation_ok(asset, prepared, open_positions, max_corr):
                continue

            entry_price = _apply_execution_price(row["open"], side, True, slippage_pct, spread_bps)
            atr_values = [col for col in df.columns if col.startswith("ATR_")]
            atr = df[atr_values[0]].loc[ts] if atr_values else np.nan
            stop_price, take_price, stop_distance = _compute_stop_take(entry_price, side, risk_cfg, atr if not np.isnan(atr) else None)

            vol = df["returns"].rolling(20, min_periods=5).std().loc[ts]

            equity_now = cash
            for pos in open_positions:
                pos_df = prepared[pos.asset]
                pos_price = _get_price_at(pos_df, ts)
                if pos_price is None:
                    continue
                if pos.side == "long":
                    equity_now += pos_price * pos.size
                else:
                    equity_now -= pos_price * pos.size

            size = _compute_position_size(
                equity=equity_now,
                price=entry_price,
                stop_distance=stop_distance,
                vol=float(vol) if vol is not None else 0.0,
                atr=float(atr) if atr is not None else 0.0,
                method=risk_cfg.get("positionSizing", "fixed_percent"),
                max_risk_pct=float(risk_cfg.get("maxRiskPerTrade", 1)),
                trades=trades,
            )

            if size <= 0:
                continue

            exposure = 0.0
            for pos in open_positions:
                pos_df = prepared[pos.asset]
                pos_price = _get_price_at(pos_df, ts)
                if pos_price is None:
                    continue
                exposure += pos_price * pos.size
            exposure += entry_price * size

            equity_for_leverage = equity_now if equity_now > 0 else cash
            if max_leverage > 0 and exposure > equity_for_leverage * max_leverage:
                continue

            entry_commission = entry_price * size * commission_pct
            if side == "long":
                cash -= entry_price * size + entry_commission
            else:
                cash += entry_price * size - entry_commission

            open_positions.append(
                Position(
                    asset=asset,
                    side=side,
                    size=size,
                    entry_price=entry_price,
                    entry_time=ts,
                    stop_price=stop_price,
                    take_price=take_price,
                    entry_commission=entry_commission,
                )
            )

        # Update equity curve
        equity = cash
        for position in open_positions:
            df = prepared[position.asset]
            close_price = _get_price_at(df, ts)
            if close_price is None:
                continue
            if position.side == "long":
                equity += close_price * position.size
            else:
                equity -= close_price * position.size

        equity_curve.append((ts, equity))

    equity_df = pd.DataFrame(equity_curve, columns=["timestamp", "equity"]).set_index("timestamp")
    trade_dicts = [asdict(trade) for trade in trades]

    logger.info("Backtest finished. Trades: %d | Final cash: %.2f", len(trades), cash)
    return {
        "equity_curve": equity_df,
        "trades": trade_dicts,
        "final_cash": cash,
        "open_positions": [asdict(pos) for pos in open_positions],
        "initial_capital": initial_capital,
    }
