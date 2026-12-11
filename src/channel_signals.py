"""Causal rejection signals from confirmed regression zones; no order execution."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from .regression_zones import geometry


SIGNAL_MODES = ("REJECTION_INNER", "REJECTION_MID", "REJECTION_CANDLE")
CANDLE_FILTERS = {
    "min_shadow_to_range": .3, "min_shadow_to_body": 1.,
    "short_max_close_position": .4, "long_min_close_position": .6,
    "min_candle_range_atr": .3,
}

DEFAULTS = {
    "signal_enabled": True, "signal_mode": "REJECTION_MID", "signal_allowed_states": ["CONFIRMED"],
    "max_rejection_bars": 3, "min_rejection_distance_atr": .1,
    "mid_touch_tolerance_atr": .1, **CANDLE_FILTERS,
    "enable_max_entry_distance": False, "max_entry_distance_atr": 2.,
    "show_signal_snapshots": True, "signal_snapshot_display_bars": 12,
    "require_directional_candle": True, "allow_same_candle_rejection": True,
    "cancel_on_zone_breakout": True, "freeze_signal_channel_version": True,
    "one_signal_per_touch": True, "rearm_distance_atr": 1.,
    "evaluation_horizons": [3, 6, 12, 24, 48, 72],
    "show_signals": True, "show_touches": True, "show_cancellations": True,
}


def validate_signal_config(raw: dict | None) -> dict:
    cfg = {**DEFAULTS, **(raw or {})}
    for key in ("signal_enabled", "require_directional_candle", "allow_same_candle_rejection",
                "cancel_on_zone_breakout", "freeze_signal_channel_version", "one_signal_per_touch",
                "show_signals", "show_touches", "show_cancellations",
                "enable_max_entry_distance", "show_signal_snapshots"):
        value = cfg[key]
        if isinstance(value, str):
            value = value.lower() in ("true", "1", "on") if value.lower() in ("true", "false", "1", "0", "on", "off") else None
        if not isinstance(value, bool):
            raise ValueError(f"signals.{key} must be boolean")
        cfg[key] = value
    if cfg["signal_mode"] == "REJECTION":
        cfg["signal_mode"] = "REJECTION_INNER"
    if cfg["signal_mode"] not in SIGNAL_MODES or cfg["signal_allowed_states"] != ["CONFIRMED"]:
        raise ValueError("Select a supported signal mode in CONFIRMED")
    for key, minimum in (("max_rejection_bars", 0), ("signal_snapshot_display_bars", 1)):
        cfg[key] = int(cfg[key])
        if cfg[key] < minimum:
            raise ValueError(f"signals.{key} must be >= {minimum}")
    for key in ("min_rejection_distance_atr", "rearm_distance_atr",
                "mid_touch_tolerance_atr", "max_entry_distance_atr", *CANDLE_FILTERS):
        value = cfg[key]
        if key in CANDLE_FILTERS and (value is None or value == ""):
            cfg[key] = None
            continue
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"signals.{key} must be finite and nonnegative")
        if key.endswith("close_position") or key == "min_shadow_to_range":
            if value > 1:
                raise ValueError(f"signals.{key} must be between 0 and 1")
        cfg[key] = value
    cfg["evaluation_horizons"] = list(dict.fromkeys(int(x) for x in cfg["evaluation_horizons"]))
    if not cfg["evaluation_horizons"] or any(x < 1 for x in cfg["evaluation_horizons"]):
        raise ValueError("Invalid signal evaluation horizons")
    return cfg


def _atr(candles: pd.DataFrame, period: int) -> np.ndarray:
    high, low, close = (pd.to_numeric(candles[k]).reset_index(drop=True) for k in ("high", "low", "close"))
    true_range = pd.concat((high - low, (high - close.shift()).abs(),
                            (low - close.shift()).abs()), axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().to_numpy()


def _zone(bounds, side):
    prefix = "lower" if side == "LONG" else "upper"
    return tuple(bounds[f"{prefix}_{edge}"] for edge in ("inner", "mid", "outer"))


def _valid_bounds(bounds):
    return all(map(math.isfinite, bounds.values())) and bounds["lower_inner"] < bounds["upper_inner"]


def _zone_touch(bar, inner, outer, sign):
    return min(sign * bar.high, sign * bar.low) <= sign * inner and max(sign * bar.high, sign * bar.low) >= sign * outer


def _rejection(bar, zone, atr, sign, mode, cfg):
    inner, mid, outer = zone
    body = sign * (bar.close - bar.open)
    if cfg["require_directional_candle"] and body <= 0:
        return False
    if mode != "REJECTION_CANDLE":
        level = mid if mode == "REJECTION_MID" else inner
        return sign * (bar.close - level) >= atr * cfg["min_rejection_distance_atr"]

    span = bar.high - bar.low
    if span <= 0 or not _zone_touch(bar, inner, outer, sign) or sign * (bar.close - outer) < 0:
        return False
    shadow = min(bar.open, bar.close) - bar.low if sign == 1 else bar.high - max(bar.open, bar.close)
    close_position = (bar.close - bar.low) / span
    limits = (
        (shadow, "min_shadow_to_range", span),
        (shadow, "min_shadow_to_body", abs(body)),
        (span, "min_candle_range_atr", atr),
    )
    if any(cfg[key] is not None and value < cfg[key] * scale for value, key, scale in limits):
        return False
    cutoff = cfg["long_min_close_position" if sign == 1 else "short_max_close_position"]
    return cutoff is None or sign * (close_position - cutoff) >= 0


def _coefficients(version):
    return {key: getattr(version, key) for key in (
        "k_high", "b_high", "k_low", "b_low", "upper_zone_half_width", "lower_zone_half_width",
    )}


def detect_signals(candles: pd.DataFrame, history: pd.DataFrame, versions: list,
                   config: dict, atr_period: int, calculation_end: int | None = None):
    cfg = validate_signal_config(config)
    signals, events = [], []
    if not cfg["signal_enabled"]:
        return signals, events
    mode = cfg["signal_mode"]
    end = len(candles) if calculation_end is None else calculation_end
    frame = candles.sort_values("timestamp").head(end).reset_index(drop=True)
    atr = _atr(frame, atr_period)
    by_id = {v.version_id: v for v in versions}
    pending = rearm = None

    for i in range(1, len(frame)):
        previous, current = history.iloc[i - 1], history.iloc[i]
        pre = by_id.get(int(previous.version_id)) if pd.notna(previous.version_id) else None
        active = by_id.get(int(current.version_id)) if pd.notna(current.version_id) else None
        bounds = geometry(pre, i) if pre is not None else None
        confirmed = (
            pre is not None and active is not None and pre.direction in ("UP", "DOWN")
            and previous.state == current.state == "CONFIRMED"
            and bool(previous.valid) and bool(current.valid)
            and pd.notna(current.channel_id) and int(current.channel_id) == pre.channel_id
            and _valid_bounds(bounds)
            and (active is pre or _valid_bounds(geometry(active, i)))
        )
        bar = frame.iloc[i]
        atr_now = float(atr[i])

        if rearm is not None:
            if not confirmed or rearm.channel_id != pre.channel_id:
                rearm = None
            else:
                side = "LONG" if pre.direction == "UP" else "SHORT"
                sign = 1 if side == "LONG" else -1
                inner, _, _ = _zone(geometry(rearm, i), side)
                if atr_now > 0 and sign * (bar.close - inner) >= cfg["rearm_distance_atr"] * atr_now:
                    rearm = None
                continue

        if pending is None:
            if not confirmed or not (math.isfinite(atr_now) and atr_now > 0):
                continue
            side = "LONG" if pre.direction == "UP" else "SHORT"
            sign = 1 if side == "LONG" else -1
            inner, mid, outer = _zone(bounds, side)
            before = geometry(pre, i - 1)
            previous_close = frame.close.iloc[i - 1]
            from_inside = before["lower_inner"] <= previous_close <= before["upper_inner"]
            from_inside &= previous_close != _zone(before, side)[0]
            touched = _zone_touch(bar, inner, outer, sign)
            if mode == "REJECTION_MID":
                extreme = bar.low if sign == 1 else bar.high
                touched &= sign * (extreme - mid) <= cfg["mid_touch_tolerance_atr"] * atr_now
            if not from_inside or not touched or sign * (bar.open - outer) < 0:
                continue
            touch = {
                "event": "TOUCH", "index": i, "time": str(bar.timestamp),
                "channel_id": pre.channel_id, "version_id": pre.version_id, "side": side,
                "signal_mode": mode, "price": float(bar.low if sign == 1 else bar.high),
                "atr_at_touch": atr_now, **_coefficients(pre),
            }
            events.append(touch)
            pending = (pre, touch, bounds)

        touch_version, touch, touch_bounds = pending
        side = touch["side"]
        sign = 1 if side == "LONG" else -1
        elapsed = i - touch["index"]
        version = touch_version if cfg["freeze_signal_channel_version"] else pre
        evaluated = geometry(version, i) if version is not None else None
        reason = None
        if current.state != "CONFIRMED":
            reason = "CHANNEL_NOT_CONFIRMED"
        elif not confirmed or pre.channel_id != touch_version.channel_id or not _valid_bounds(evaluated):
            reason = "CHANNEL_CHANGED_OR_INVALID"
        else:
            zone = _zone(evaluated, side)
            inner, mid, outer = zone
            if cfg["cancel_on_zone_breakout"] and sign * (bar.close - outer) < 0:
                reason = "ZONE_BREAKOUT"
            elif elapsed > cfg["max_rejection_bars"]:
                reason = "TIMEOUT"
            elif (elapsed or cfg["allow_same_candle_rejection"]) and atr_now > 0 and _rejection(
                    bar, zone, atr_now, sign, mode, cfg):
                distance = abs(float(bar.close) - mid) / atr_now
                if cfg["enable_max_entry_distance"] and distance > cfg["max_entry_distance_atr"]:
                    reason = "ENTRY_TOO_FAR"
                else:
                    touch_inner, touch_mid, touch_outer = _zone(touch_bounds, side)
                    target = evaluated["upper_inner" if sign == 1 else "lower_inner"]
                    signal = {
                        "signal_id": len(signals) + 1, "channel_id": version.channel_id,
                        "channel_version_id": version.version_id, "touch_version_id": touch_version.version_id,
                        "channel_direction": version.direction, "signal_type": side, "signal_mode": mode,
                        "touch_index": touch["index"], "touch_time": touch["time"], "touch_price": touch["price"],
                        "signal_index": i, "signal_time": str(bar.timestamp), "signal_price": float(bar.close),
                        "confirmation_bars": elapsed, "atr_at_touch": touch["atr_at_touch"], "atr_at_signal": atr_now,
                        "zone_inner": touch_inner, "zone_mid": touch_mid, "zone_outer": touch_outer,
                        "zone_width": abs(touch_outer - touch_inner),
                        "channel_width": touch_bounds["upper_mid"] - touch_bounds["lower_mid"],
                        "rejection_distance_atr": sign * (float(bar.close) - (inner if mode == "REJECTION_INNER" else mid)) / atr_now,
                        "entry_distance_atr": distance, "distance_to_opposite_zone": abs(target - float(bar.close)),
                        "r2_high": version.r2_high, "r2_low": version.r2_low, **_coefficients(version),
                    }
                    signals.append(signal)
                    events.append({"event": "SIGNAL_GENERATED", "index": i, "time": str(bar.timestamp),
                                   "channel_id": version.channel_id, "signal_id": signal["signal_id"],
                                   "side": side, "signal_mode": mode})
                    pending = None
                    if cfg["one_signal_per_touch"]:
                        rearm = version
        if reason is not None:
            events.append({"event": "CANCELLED", "index": i, "time": str(bar.timestamp),
                           "channel_id": touch_version.channel_id, "version_id": touch_version.version_id,
                           "side": side, "signal_mode": mode, "reason": reason})
            pending = None
            rearm = touch_version
    return signals, events


def evaluate_signals(candles: pd.DataFrame, signals: list[dict], horizons: list[int]) -> pd.DataFrame:
    frame = candles.sort_values("timestamp").reset_index(drop=True)
    rows = []
    for signal in signals:
        i, entry = signal["signal_index"], signal["signal_price"]
        long = signal["signal_type"] == "LONG"
        for horizon in horizons:
            future = frame.iloc[i + 1:i + 1 + horizon]
            complete = len(future) == horizon
            favorable = (future.high.max() - entry if long else entry - future.low.min()) if len(future) else np.nan
            adverse = (entry - future.low.min() if long else future.high.max() - entry) if len(future) else np.nan
            mid_at = lambda j: ((signal["k_high"] + signal["k_low"]) * j + signal["b_high"] + signal["b_low"]) / 2
            opposite_at = lambda j: ((signal["k_high"] * j + signal["b_high"] - signal["upper_zone_half_width"])
                                     if long else (signal["k_low"] * j + signal["b_low"] + signal["lower_zone_half_width"]))
            entry_outer_at = lambda j: ((signal["k_low"] * j + signal["b_low"] - signal["lower_zone_half_width"])
                                        if long else (signal["k_high"] * j + signal["b_high"] + signal["upper_zone_half_width"]))
            mid_hit = opposite_hit = breakout = None
            for j, bar in future.iterrows():
                if mid_hit is None and (bar.high >= mid_at(j) if long else bar.low <= mid_at(j)):
                    mid_hit = j - i
                if opposite_hit is None and (bar.high >= opposite_at(j) if long else bar.low <= opposite_at(j)):
                    opposite_hit = j - i
                if breakout is None and (bar.close < entry_outer_at(j) if long else bar.close > entry_outer_at(j)):
                    breakout = j - i
            atr = signal["atr_at_signal"]
            rows.append({"signal_id": signal["signal_id"], "signal_type": signal["signal_type"],
                         "signal_mode": signal["signal_mode"], "horizon": horizon,
                         "complete": complete, "evaluated_candles": len(future), "mfe": favorable, "mae": adverse,
                         "directional_close_change": ((future.close.iloc[-1] - entry) * (1 if long else -1)) if len(future) else np.nan,
                         "mfe_pct": 100 * favorable / entry, "mae_pct": 100 * adverse / entry,
                         "mfe_atr": favorable / atr if atr > 0 else np.nan, "mae_atr": adverse / atr if atr > 0 else np.nan,
                         "mid_reached": mid_hit is not None, "opposite_zone_reached": opposite_hit is not None,
                         "entry_zone_broken": breakout is not None, "bars_to_mid": mid_hit,
                         "bars_to_opposite_zone": opposite_hit, "bars_to_entry_breakout": breakout})
    columns = ("signal_id signal_type signal_mode horizon complete evaluated_candles mfe mae directional_close_change "
               "mfe_pct mae_pct mfe_atr mae_atr mid_reached opposite_zone_reached entry_zone_broken "
               "bars_to_mid bars_to_opposite_zone bars_to_entry_breakout").split()
    return pd.DataFrame(rows, columns=columns)


def signal_statistics(signals: list[dict], events: list[dict], evaluation: pd.DataFrame, horizon: int = 24) -> list[dict]:
    rows = []
    for side in ("ALL", "LONG", "SHORT"):
        ss = [s for s in signals if side == "ALL" or s["signal_type"] == side]
        touches = [e for e in events if e["event"] == "TOUCH" and (side == "ALL" or e["side"] == side)]
        cancelled = [e for e in events if e["event"] == "CANCELLED" and (side == "ALL" or e["side"] == side)]
        sample = evaluation[(evaluation.horizon == horizon) & evaluation.complete & evaluation.signal_id.isin([s["signal_id"] for s in ss])] if not evaluation.empty else pd.DataFrame()
        def stat(column, method):
            if sample.empty:
                return None
            value = getattr(sample[column], method)()
            return None if pd.isna(value) else float(value)
        rows.append({"side": side, "signals": len(ss), "long": sum(s["signal_type"] == "LONG" for s in ss),
                     "short": sum(s["signal_type"] == "SHORT" for s in ss), "touches": len(touches),
                     "confirmed_rejections": len(ss), "cancelled": len(cancelled),
                     "touch_to_signal_pct": 100 * len(ss) / len(touches) if touches else None,
                     "complete_evaluations": len(sample), "horizon": horizon,
                     "mfe_mean": stat("mfe", "mean"), "mfe_median": stat("mfe", "median"),
                     "mfe_p25": float(sample.mfe.quantile(.25)) if not sample.empty else None,
                     "mfe_p75": float(sample.mfe.quantile(.75)) if not sample.empty else None,
                     "mae_mean": stat("mae", "mean"), "mae_median": stat("mae", "median"),
                     "mae_p25": float(sample.mae.quantile(.25)) if not sample.empty else None,
                     "mae_p75": float(sample.mae.quantile(.75)) if not sample.empty else None,
                     "mid_reached_pct": 100 * stat("mid_reached", "mean") if not sample.empty else None,
                     "opposite_reached_pct": 100 * stat("opposite_zone_reached", "mean") if not sample.empty else None,
                     "mean_entry_distance_atr": float(np.mean([s["entry_distance_atr"] for s in ss])) if ss else None,
                     "mean_confirmation_bars": float(np.mean([s["confirmation_bars"] for s in ss])) if ss else None,
                     "entry_breakout_pct": 100 * stat("entry_zone_broken", "mean") if not sample.empty else None,
                     "mean_bars_to_mid": stat("bars_to_mid", "mean"),
                     "mean_bars_to_opposite": stat("bars_to_opposite_zone", "mean")})
    return rows
