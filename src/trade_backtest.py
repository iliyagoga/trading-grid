"""Causal execution of existing channel signals; no channel or signal generation here."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


TP_MODES = ("RISK_REWARD", "CHANNEL_WIDTH", "OPPOSITE_ZONE")
DEFAULTS = {
    "backtest_enabled": True, "entry_mode": "NEXT_CANDLE_OPEN", "sl_mode": "CHANNEL_STRUCTURE_ATR",
    "sl_buffer_atr": 1., "tp_mode": "RISK_REWARD", "backtest_tp_modes": list(TP_MODES),
    "risk_reward": 2., "tp_channel_fraction": .5,
    "enable_min_risk_reward": False, "min_risk_reward": 2.,
    "min_sl_distance_atr": None, "max_sl_distance_atr": None,
    "max_holding_bars": 72, "initial_capital": 1000., "leverage": 3.,
    "position_sizing_mode": "FIXED_RISK", "risk_per_trade": .01,
    "margin_fraction": .20, "max_margin_fraction": .50, "max_open_positions_per_asset": 1,
    "entry_fee_rate": .0005, "exit_fee_rate": .0005, "slippage_bps": 2.,
    "enable_funding": False, "intrabar_conflict_mode": "STOP_FIRST",
    "enable_break_even": False, "enable_trailing_stop": False, "enable_partial_close": False,
    "enable_health_exit": False, "enable_channel_completed_exit": False,
    "enable_channel_breakout_exit": False, "show_trades": True,
    "funding_csv": None, "instrument_spec": None,
    "holding_study_enabled": False, "holding_periods": [72, 120, 168, 336, None],
    "show_timeout_extensions": False,
}
TRADE_COLUMNS = ("trade_id signal_id channel_id channel_version_id channel_direction channel_state_at_signal "
                 "side touch_index touch_time signal_index signal_time entry_index entry_time entry_price "
                 "k_high b_high k_low b_low upper_zone_half_width lower_zone_half_width "
                 "stop_loss take_profit sl_mode tp_mode stop_loss_pct take_profit_pct risk_reward "
                 "correction_extreme atr_at_signal channel_width health_score quantity contracts leverage margin "
                 "position_notional initial_risk exit_index exit_time exit_price exit_reason holding_bars gross_pnl "
                 "net_pnl entry_fee exit_fee entry_slippage_cost exit_slippage_cost funding_pnl "
                 "pnl_pct_price pnl_pct_margin pnl_pct_equity realized_r "
                 "mfe_pct mae_pct equity_before equity_after intrabar_conflict exit_bar_extremes_excluded").split()


def validate_trade_config(raw: dict | None) -> dict:
    cfg = {**deepcopy(DEFAULTS), **(raw or {})}
    for key in ("backtest_enabled", "enable_min_risk_reward", "enable_funding", "enable_break_even",
                "enable_trailing_stop", "enable_partial_close", "enable_health_exit",
                "enable_channel_completed_exit", "enable_channel_breakout_exit", "show_trades",
                "holding_study_enabled", "show_timeout_extensions"):
        value = cfg[key]
        if isinstance(value, str) and value.lower() in ("true", "false", "1", "0", "on", "off"):
            value = value.lower() in ("true", "1", "on")
        if not isinstance(value, bool):
            raise ValueError(f"trade_backtest.{key} must be boolean")
        cfg[key] = value
    if cfg["entry_mode"] != "NEXT_CANDLE_OPEN" or cfg["sl_mode"] != "CHANNEL_STRUCTURE_ATR":
        raise ValueError("unsupported entry or stop loss mode")
    if cfg["tp_mode"] not in TP_MODES or cfg["position_sizing_mode"] not in ("FIXED_MARGIN", "FIXED_RISK"):
        raise ValueError("unsupported TP or sizing mode")
    if cfg["intrabar_conflict_mode"] != "STOP_FIRST":
        raise ValueError("intrabar_conflict_mode must be STOP_FIRST")
    if not isinstance(cfg["backtest_tp_modes"], list) or not cfg["backtest_tp_modes"] or any(mode not in TP_MODES for mode in cfg["backtest_tp_modes"]):
        raise ValueError("invalid backtest_tp_modes")
    cfg["backtest_tp_modes"] = list(dict.fromkeys(cfg["backtest_tp_modes"]))
    periods = cfg["holding_periods"]
    if not isinstance(periods, list) or not periods:
        raise ValueError("trade_backtest.holding_periods must be a nonempty list")
    normalized = []
    for period in periods:
        if period is not None:
            if isinstance(period, bool) or int(period) != float(period) or int(period) < 1:
                raise ValueError("holding periods must be positive integers or null")
            period = int(period)
        if period not in normalized:
            normalized.append(period)
    if 72 not in normalized:
        raise ValueError("holding_periods must include the 72-bar baseline")
    cfg["holding_periods"] = normalized
    for key in ("max_holding_bars", "max_open_positions_per_asset"):
        if cfg[key] is not None:
            cfg[key] = int(cfg[key])
            if cfg[key] < 1:
                raise ValueError(f"trade_backtest.{key} must be positive")
    if cfg["max_open_positions_per_asset"] != 1:
        raise ValueError("this iteration supports one position per asset")
    for key in ("sl_buffer_atr", "risk_reward", "tp_channel_fraction", "min_risk_reward",
                "initial_capital", "leverage", "risk_per_trade", "margin_fraction", "max_margin_fraction",
                "entry_fee_rate", "exit_fee_rate", "slippage_bps", "min_sl_distance_atr", "max_sl_distance_atr"):
        if cfg[key] is None:
            continue
        cfg[key] = float(cfg[key])
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"trade_backtest.{key} must be finite and nonnegative")
    if (cfg["initial_capital"] <= 0 or cfg["leverage"] <= 0 or cfg["risk_reward"] <= 0
            or cfg["tp_channel_fraction"] <= 0 or cfg["risk_per_trade"] <= 0
            or not 0 < cfg["margin_fraction"] <= cfg["max_margin_fraction"] <= 1):
        raise ValueError("invalid trade capital or target settings")
    if (cfg["min_sl_distance_atr"] is not None and cfg["max_sl_distance_atr"] is not None
            and cfg["min_sl_distance_atr"] > cfg["max_sl_distance_atr"]):
        raise ValueError("minimum SL distance exceeds maximum")
    return cfg


def _slippage(price: float, side: str, opening: bool, bps: float) -> float:
    sign = 1 if side == "LONG" else -1
    return price * (1 + sign * (1 if opening else -1) * bps / 10000)


def _tick_price(price: float, side: str, opening: bool, spec: dict | None) -> float:
    if not spec or not spec.get("tickSz"):
        return price
    tick = float(spec["tickSz"])
    if tick <= 0:
        raise ValueError("instrument tickSz must be positive")
    buy = (side == "LONG") == opening
    return (math.ceil(price / tick - 1e-10) if buy else math.floor(price / tick + 1e-10)) * tick


def _bounds(signal: dict, index: int) -> dict[str, float]:
    upper = float(signal["k_high"]) * index + float(signal["b_high"])
    lower = float(signal["k_low"]) * index + float(signal["b_low"])
    return {"upper_inner": upper - float(signal["upper_zone_half_width"]),
            "upper_outer": upper + float(signal["upper_zone_half_width"]),
            "lower_inner": lower + float(signal["lower_zone_half_width"]),
            "lower_outer": lower - float(signal["lower_zone_half_width"])}


def stop_loss(frame: pd.DataFrame, signal: dict, entry_index: int, cfg: dict) -> tuple[float, float]:
    correction = frame.iloc[int(signal["touch_index"]):int(signal["signal_index"]) + 1]
    if correction.empty:
        raise ValueError("empty correction interval")
    bounds = _bounds(signal, entry_index)
    atr = float(signal["atr_at_signal"])
    if signal["signal_type"] == "LONG":
        extreme = float(correction.low.min())
        return min(bounds["lower_outer"], extreme) - atr * cfg["sl_buffer_atr"], extreme
    extreme = float(correction.high.max())
    return max(bounds["upper_outer"], extreme) + atr * cfg["sl_buffer_atr"], extreme


def take_profit(signal: dict, entry_index: int, entry: float, stop: float, cfg: dict, mode: str) -> tuple[float, float]:
    bounds = _bounds(signal, entry_index)
    side = signal["signal_type"]
    sign = 1 if side == "LONG" else -1
    width = bounds["upper_inner"] - bounds["lower_inner"]
    risk = abs(entry - stop)
    if mode == "RISK_REWARD":
        return entry + sign * risk * cfg["risk_reward"], width
    if mode == "CHANNEL_WIDTH":
        base = bounds["lower_inner"] if side == "LONG" else bounds["upper_inner"]
        return base + sign * width * cfg["tp_channel_fraction"], width
    return (bounds["upper_inner"] if side == "LONG" else bounds["lower_inner"]), width


def _instrument_quantity(raw: float, spec: dict | None) -> tuple[float, float | None]:
    if not spec:
        return raw, None
    ct = float(spec["ctVal"])
    lot = float(spec["lotSz"])
    minimum = float(spec["minSz"])
    if ct <= 0 or lot <= 0 or minimum <= 0 or spec.get("ctValCcy") not in (None, "", spec.get("base_currency")):
        raise ValueError("unsupported instrument specification")
    contracts = math.floor((raw / ct + 1e-12) / lot) * lot
    return (contracts * ct, contracts) if contracts + 1e-12 >= minimum else (0., 0.)


def position_size(equity: float, entry: float, stop: float, cfg: dict, side: str,
                  spec: dict | None = None) -> tuple[float, float, float, float | None]:
    risk = abs(entry - stop)
    stop_fill = _slippage(stop, side, False, cfg["slippage_bps"])
    expected_loss = abs(entry - stop_fill) + entry * cfg["entry_fee_rate"] + stop_fill * cfg["exit_fee_rate"]
    if cfg["position_sizing_mode"] == "FIXED_RISK":
        raw = equity * cfg["risk_per_trade"] / expected_loss
    else:
        raw = equity * cfg["margin_fraction"] * cfg["leverage"] / entry
    affordable = equity * cfg["max_margin_fraction"] / (entry / cfg["leverage"] + entry * cfg["entry_fee_rate"])
    raw = min(raw, affordable)
    quantity, contracts = _instrument_quantity(raw, spec)
    notional = quantity * entry
    margin = notional / cfg["leverage"]
    if quantity <= 0 or margin + notional * cfg["entry_fee_rate"] > equity + 1e-9:
        return 0., 0., 0., contracts
    return quantity, margin, quantity * expected_loss, contracts


@dataclass
class _Position:
    trade: dict
    mfe: float = 0.
    mae: float = 0.
    funding: float = 0.


def _close(position: _Position, bar, index: int, reason: str, price: float, cash: float,
           cfg: dict, conflict: bool = False, reference: float | None = None) -> tuple[dict, float]:
    trade = position.trade
    side = trade["side"]
    sign = 1 if side == "LONG" else -1
    quantity = trade["quantity"]
    exit_fee = abs(price * quantity) * cfg["exit_fee_rate"]
    gross = sign * (price - trade["entry_price"]) * quantity
    net = gross - trade["entry_fee"] - exit_fee + position.funding
    cash += gross - exit_fee
    favorable = max(position.mfe, sign * (price - trade["entry_price"]), 0.)
    adverse = max(position.mae, -sign * (price - trade["entry_price"]), 0.)
    trade.update(exit_index=index, exit_time=str(bar.timestamp), exit_price=price, exit_reason=reason,
                 holding_bars=index - trade["entry_index"] + 1, gross_pnl=gross, net_pnl=net,
                 exit_fee=exit_fee, funding_pnl=position.funding,
                 exit_slippage_cost=abs(price - reference) * quantity if reference is not None else 0.,
                 pnl_pct_price=100 * sign * (price - trade["entry_price"]) / trade["entry_price"],
                 pnl_pct_margin=100 * net / trade["margin"],
                 pnl_pct_equity=100 * net / trade["equity_before"],
                 realized_r=net / trade["initial_risk"],
                 mfe_pct=100 * favorable / trade["entry_price"],
                 mae_pct=100 * adverse / trade["entry_price"], equity_after=cash,
                 intrabar_conflict=conflict, exit_bar_extremes_excluded=True)
    return trade, cash


def simulate_trades(frame: pd.DataFrame, signals: list[dict], cfg: dict, mode: str,
                    *, history: pd.DataFrame | None = None, health: dict | None = None,
                    funding: pd.DataFrame | None = None, spec: dict | None = None,
                    calculation_end: int | None = None) -> dict:
    """One independent TP run; every decision uses only known signal and current candle data."""
    cfg = validate_trade_config(cfg)
    if mode not in TP_MODES:
        raise ValueError("invalid TP mode")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    end = min(calculation_end or len(frame), len(frame))
    ordered = sorted((s for s in signals if int(s["signal_index"]) < end), key=lambda s: (s["signal_index"], str(s["signal_id"])))
    by_index = {}
    for signal in ordered:
        by_index.setdefault(int(signal["signal_index"]), []).append(signal)
    funding_rows = {} if funding is None else {pd.Timestamp(row.timestamp): float(row.fundingRate)
                                            for row in funding.itertuples(index=False)}
    funding_status = "disabled" if not cfg["enable_funding"] else "available" if funding_rows else "missing_data"
    cash = cfg["initial_capital"]
    position = None
    pending = None
    trades, skipped, equity_rows = [], [], []
    for i in range(end):
        bar = frame.iloc[i]
        if pending is not None:
            signal = pending
            pending = None
            side = signal["signal_type"]
            entry = _tick_price(_slippage(float(bar.open), side, True, cfg["slippage_bps"]), side, True, spec)
            atr = float(signal["atr_at_signal"])
            reason = None
            if not math.isfinite(atr) or atr <= 0:
                reason = "INVALID_ATR"
            else:
                stop, extreme = stop_loss(frame, signal, i, cfg)
                stop = _tick_price(stop, side, False, spec)
                risk = abs(entry - stop)
                tp, width = take_profit(signal, i, entry, stop, cfg, mode)
                tp = _tick_price(tp, side, False, spec)
                sign = 1 if side == "LONG" else -1
                actual_rr = sign * (tp - entry) / risk if risk > 0 else float("nan")
                if not all(map(math.isfinite, (entry, stop, tp, risk, width))) or risk <= 0 or sign * (entry - stop) <= 0:
                    reason = "INVALID_STOP_LOSS"
                elif width <= 0 or sign * (tp - entry) <= 0:
                    reason = "INVALID_TAKE_PROFIT"
                elif cfg["min_sl_distance_atr"] is not None and risk < cfg["min_sl_distance_atr"] * atr:
                    reason = "STOP_TOO_CLOSE"
                elif cfg["max_sl_distance_atr"] is not None and risk > cfg["max_sl_distance_atr"] * atr:
                    reason = "STOP_TOO_FAR"
                elif cfg["enable_min_risk_reward"] and actual_rr < cfg["min_risk_reward"]:
                    reason = "RISK_REWARD_TOO_LOW"
                else:
                    quantity, margin, initial_risk, contracts = position_size(cash, entry, stop, cfg, side, spec)
                    if quantity <= 0:
                        reason = "INSUFFICIENT_CAPITAL"
                    else:
                        entry_fee = quantity * entry * cfg["entry_fee_rate"]
                        trade = {"trade_id": len(trades) + 1, "signal_id": signal["signal_id"],
                                 "channel_id": signal["channel_id"], "channel_version_id": signal["channel_version_id"],
                                 "channel_direction": signal["channel_direction"],
                                 "channel_state_at_signal": signal["channel_state_at_signal"],
                                 "side": side, "touch_index": signal["touch_index"], "touch_time": signal["touch_time"],
                                 "signal_index": signal["signal_index"], "signal_time": signal["signal_time"],
                                 "entry_index": i, "entry_time": str(bar.timestamp), "entry_price": entry,
                                 **{key: signal[key] for key in ("k_high", "b_high", "k_low", "b_low",
                                                                "upper_zone_half_width", "lower_zone_half_width")},
                                 "stop_loss": stop, "take_profit": tp, "sl_mode": cfg["sl_mode"], "tp_mode": mode,
                                 "stop_loss_pct": 100 * risk / entry,
                                 "take_profit_pct": 100 * sign * (tp - entry) / entry,
                                 "risk_reward": actual_rr, "correction_extreme": extreme,
                                 "atr_at_signal": atr, "channel_width": width,
                                 "health_score": signal.get("health_score"), "quantity": quantity,
                                 "contracts": contracts, "leverage": cfg["leverage"], "margin": margin,
                                 "position_notional": quantity * entry, "initial_risk": initial_risk,
                                 "entry_fee": entry_fee,
                                 "entry_slippage_cost": abs(entry - float(bar.open)) * quantity,
                                 "equity_before": cash}
                        cash -= entry_fee
                        position = _Position(trade)
                        trades.append(trade)
            if reason:
                skipped.append({"signal_id": signal["signal_id"], "signal_index": signal["signal_index"],
                                "channel_id": signal["channel_id"], "tp_mode": mode, "reason": reason})
        occupied = position is not None
        if position is not None:
            trade = position.trade
            side = trade["side"]
            long = side == "LONG"
            stop, tp = trade["stop_loss"], trade["take_profit"]
            sl_hit = float(bar.low) <= stop if long else float(bar.high) >= stop
            tp_hit = float(bar.high) >= tp if long else float(bar.low) <= tp
            conflict = sl_hit and tp_hit
            if sl_hit:
                raw = float(bar.open) if ((long and bar.open <= stop) or (not long and bar.open >= stop)) else stop
                price = _tick_price(_slippage(raw, side, False, cfg["slippage_bps"]), side, False, spec)
                reason = "STOP_LOSS"
            elif tp_hit:
                raw, price, reason = tp, tp, "TAKE_PROFIT"
            else:
                price = None
                reason = None
                raw = None
            if reason is None and cfg["max_holding_bars"] is not None and i - trade["entry_index"] + 1 >= cfg["max_holding_bars"]:
                raw = float(bar.close)
                price, reason = _tick_price(_slippage(raw, side, False, cfg["slippage_bps"]), side, False, spec), "TIMEOUT"
            if reason is None and history is not None and i < len(history):
                state = history.iloc[i]
                same_channel = pd.notna(state.channel_id) and int(state.channel_id) == int(trade["channel_id"])
                if cfg["enable_channel_completed_exit"] and not same_channel:
                    reason = "CHANNEL_COMPLETED"
                elif cfg["enable_channel_breakout_exit"] and same_channel and state.state == "BREAKOUT_PENDING":
                    reason = "CHANNEL_BREAKOUT"
                elif cfg["enable_health_exit"] and same_channel and health and health.get(i, {}).get("health_state") == "CRITICAL":
                    reason = "TREND_HEALTH_FAILED"
                if reason:
                    raw = float(bar.close)
                    price = _tick_price(_slippage(raw, side, False, cfg["slippage_bps"]), side, False, spec)
            if reason is not None:
                _, cash = _close(position, bar, i, reason, price, cash, cfg, conflict, raw)
                position = None
            else:
                sign = 1 if long else -1
                position.mfe = max(position.mfe, sign * (float(bar.high if long else bar.low) - trade["entry_price"]))
                position.mae = max(position.mae, -sign * (float(bar.low if long else bar.high) - trade["entry_price"]))
                if cfg["enable_funding"] and pd.Timestamp(bar.timestamp) in funding_rows:
                    payment = -sign * trade["quantity"] * float(bar.close) * funding_rows[pd.Timestamp(bar.timestamp)]
                    position.funding += payment
                    cash += payment
        unrealized = (1 if position.trade["side"] == "LONG" else -1) * (float(bar.close) - position.trade["entry_price"]) * position.trade["quantity"] if position else 0.
        equity_rows.append({"index": i, "time": str(bar.timestamp), "cash": cash, "unrealized_pnl": unrealized,
                            "equity": cash + unrealized, "in_position": occupied,
                            "cumulative_r": sum(t.get("realized_r", 0.) for t in trades)})
        for signal in by_index.get(i, []):
            side = signal["signal_type"]
            if position is not None or pending is not None:
                reason = "POSITION_ALREADY_OPEN"
            elif (side == "LONG" and signal["channel_direction"] != "UP") or (side == "SHORT" and signal["channel_direction"] != "DOWN"):
                reason = "SIGNAL_DIRECTION_MISMATCH"
            elif i + 1 >= end:
                reason = "NO_NEXT_CANDLE"
            else:
                pending = signal
                continue
            skipped.append({"signal_id": signal["signal_id"], "signal_index": i,
                            "channel_id": signal["channel_id"], "tp_mode": mode, "reason": reason})
    if position is not None:
        last = frame.iloc[end - 1]
        raw = float(last.close)
        price = _tick_price(_slippage(raw, position.trade["side"], False, cfg["slippage_bps"]),
                            position.trade["side"], False, spec)
        _, cash = _close(position, last, end - 1, "END_OF_DATA", price, cash, cfg, reference=raw)
        equity_rows[-1].update(cash=cash, unrealized_pnl=0., equity=cash, in_position=True,
                               cumulative_r=sum(t.get("realized_r", 0.) for t in trades))
    equity = pd.DataFrame(equity_rows)
    equity["running_peak"] = equity.equity.cummax().clip(lower=cfg["initial_capital"])
    equity["drawdown_pct"] = 100 * (equity.equity / equity.running_peak - 1)
    return {"tp_mode": mode, "trades": trades, "skipped_signals": skipped, "equity_curve": equity,
            "summary": trade_statistics(trades, skipped, equity, cfg, funding_status)}


def trade_statistics(trades: list[dict], skipped: list[dict], equity: pd.DataFrame, cfg: dict,
                     funding_status: str) -> dict:
    closed = [t for t in trades if t.get("exit_reason") is not None]
    pnl = [t["net_pnl"] for t in closed]
    positive = [p for p in pnl if p > 0]
    negative = [p for p in pnl if p < 0]
    gain, loss = sum(positive), -sum(negative)
    streak_win = streak_loss = longest_win = longest_loss = 0
    for value in pnl:
        streak_win = streak_win + 1 if value > 0 else 0
        streak_loss = streak_loss + 1 if value < 0 else 0
        longest_win = max(longest_win, streak_win)
        longest_loss = max(longest_loss, streak_loss)
    start = cfg["initial_capital"]
    finish = float(equity.equity.iloc[-1]) if len(equity) else start
    def cohorts(key):
        groups = {}
        for trade in closed:
            groups.setdefault(str(trade[key]), []).append(trade)
        result = {}
        for label, items in groups.items():
            values = [t["net_pnl"] for t in items]
            gains = sum(max(value, 0.) for value in values)
            losses = -sum(min(value, 0.) for value in values)
            result[label] = {"trades": len(items), "net_pnl": sum(values),
                             "win_rate_pct": 100 * sum(value > 0 for value in values) / len(values),
                             "profit_factor": gains / losses if losses else None,
                             "expectancy_usdt": float(np.mean(values)),
                             "expectancy_r": float(np.mean([t["realized_r"] for t in items]))}
        return result
    return {"initial_capital": start, "final_capital": finish, "net_profit": finish - start,
            "net_profit_pct": 100 * (finish / start - 1), "opened_trades": len(trades),
            "closed_trades": len(closed), "wins": len(positive), "losses": len(negative),
            "win_rate_pct": 100 * len(positive) / len(closed) if closed else None,
            "profit_factor": gain / loss if loss else None,
            "expectancy_usdt": float(np.mean(pnl)) if pnl else None,
            "expectancy_r": float(np.mean([t["realized_r"] for t in closed])) if closed else None,
            "average_win": float(np.mean(positive)) if positive else None,
            "average_loss": float(np.mean(negative)) if negative else None,
            "average_realized_r": float(np.mean([t["realized_r"] for t in closed])) if closed else None,
            "max_drawdown_pct": float(equity.drawdown_pct.min()) if len(equity) else 0.,
            "longest_win_streak": longest_win, "longest_loss_streak": longest_loss,
            "average_holding_bars": float(np.mean([t["holding_bars"] for t in closed])) if closed else None,
            "exit_reasons": dict(Counter(t["exit_reason"] for t in closed)),
            "total_fees": sum(t["entry_fee"] + t["exit_fee"] for t in closed),
            "total_slippage_cost": sum(t["entry_slippage_cost"] + t["exit_slippage_cost"] for t in closed),
            "total_trading_cost": sum(t["entry_fee"] + t["exit_fee"] + t["entry_slippage_cost"] + t["exit_slippage_cost"] for t in closed),
            "total_funding_pnl": sum(t["funding_pnl"] for t in closed),
            "skipped_signals": len(skipped), "skip_reasons": dict(Counter(s["reason"] for s in skipped)),
            "time_in_position_pct": 100 * float(equity.in_position.mean()) if len(equity) else 0.,
            "end_of_data_trades": sum(t["exit_reason"] == "END_OF_DATA" for t in closed),
            "funding_status": funding_status,
            "liquidation_model": "not simulated", "instrument_spec": "applied" if any(t.get("contracts") is not None for t in closed) else "not supplied",
            "by_side": cohorts("side"), "by_channel_state": cohorts("channel_state_at_signal"),
            "by_channel_id": cohorts("channel_id")}


def compare_tp_modes(runs: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparison = pd.DataFrame([{"tp_mode": mode, **run["summary"]} for mode, run in runs.items()])
    by_mode = {mode: {str(t["signal_id"]): t for t in run["trades"]} for mode, run in runs.items()}
    common = set.intersection(*(set(items) for items in by_mode.values())) if by_mode else set()
    exits = pd.DataFrame([{"signal_id": sid, **{f"{mode}_{field}": by_mode[mode][sid][field]
                                for mode in runs for field in ("trade_id", "exit_reason", "exit_index", "net_pnl", "realized_r")}}
                          for sid in sorted(common)])
    return comparison, exits


def export_trade_backtest(output: str | Path, runs: dict[str, dict], cfg: dict) -> dict:
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for mode, run in runs.items():
        folder = out / mode.lower()
        folder.mkdir(exist_ok=True)
        trades = pd.DataFrame(run["trades"], columns=TRADE_COLUMNS)
        skipped = pd.DataFrame(run["skipped_signals"], columns=["signal_id", "signal_index", "channel_id", "tp_mode", "reason"])
        trades.to_csv(folder / "trades.csv", index=False)
        (folder / "trades.json").write_text(json.dumps(run["trades"], indent=2, ensure_ascii=False), encoding="utf-8")
        skipped.to_csv(folder / "skipped_signals.csv", index=False)
        equity = run["equity_curve"]
        equity.to_csv(folder / "equity_curve.csv", index=False)
        equity[["index", "time", "drawdown_pct"]].to_csv(folder / "drawdown.csv", index=False)
        (folder / "backtest_summary.json").write_text(json.dumps(run["summary"], indent=2, ensure_ascii=False), encoding="utf-8")
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        for ax, col, label in zip(axes, ("equity", "drawdown_pct", "cumulative_r"), ("Equity (USDT)", "Drawdown (%)", "Cumulative R")):
            ax.plot(equity["index"], equity[col], linewidth=1)
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[-1].set_xlabel("Candle index")
        fig.tight_layout()
        fig.savefig(folder / "performance.png", dpi=140)
        plt.close(fig)
        paths[mode] = str(folder)
    comparison, common = compare_tp_modes(runs)
    comparison.to_csv(out / "backtest_comparison.csv", index=False)
    common.to_csv(out / "trade_exit_comparison.csv", index=False)
    (out / "backtest_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"directory": str(out), "modes": paths, "comparison_csv": str(out / "backtest_comparison.csv"),
            "trade_exit_comparison_csv": str(out / "trade_exit_comparison.csv")}


def run_trade_backtest(frame: pd.DataFrame, signals: list[dict], config: dict, *, history=None,
                       health=None, funding=None, spec=None, calculation_end=None, output=None) -> dict:
    cfg = validate_trade_config(config)
    if not cfg["backtest_enabled"]:
        return {"enabled": False}
    if spec is None and isinstance(cfg.get("instrument_spec"), dict):
        spec = cfg["instrument_spec"]
    runs = {mode: simulate_trades(frame, signals, cfg, mode, history=history, health=health,
                                  funding=funding, spec=spec, calculation_end=calculation_end)
            for mode in cfg["backtest_tp_modes"]}
    result = {"enabled": True, "runs": runs, "comparison": compare_tp_modes(runs)[0]}
    if output is not None:
        result["files"] = export_trade_backtest(output, runs, cfg)
    return result
