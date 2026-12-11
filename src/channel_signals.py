"""Causal rejection signals from confirmed regression zones; no order execution."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .regression_zones import geometry
from .trend_health import HEALTH_DEFAULTS, HEALTH_INTS, HEALTH_RATIOS, HEALTH_STATES, HEALTH_WEIGHTS, SCORE_FIELDS, assess_trend_health


SIGNAL_MODES = ("REJECTION_INNER", "REJECTION_MID", "REJECTION_CANDLE")
CANDLE_FILTERS = {
    "min_shadow_to_range": .3, "min_shadow_to_body": 1.,
    "short_max_close_position": .4, "long_min_close_position": .6,
    "min_candle_range_atr": .3,
}

REARM_MODES = ("ATR", "CHANNEL_WIDTH", "HYBRID")

DEFAULTS = {
    **HEALTH_DEFAULTS, "enable_adaptive_rearm": True, "rearm_mode": "HYBRID",
    "rearm_channel_fraction": .30, "min_bars_between_signals": 6, "require_new_correction": True,
    "show_rearm_points": True, "show_rearm_level": False, "show_trend_health": True,
    "signal_enabled": True, "signal_mode": "REJECTION_MID", "signal_allowed_states": ["CONFIRMED"],
    "allowed_forming_health_states": ["HEALTHY"],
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
                "enable_max_entry_distance", "show_signal_snapshots", "enable_trend_health_filter",
                "enable_adaptive_rearm", "require_new_correction", "show_rearm_points",
                "show_rearm_level", "show_trend_health"):
        value = cfg[key]
        if isinstance(value, str):
            value = value.lower() in ("true", "1", "on") if value.lower() in ("true", "false", "1", "0", "on", "off") else None
        if not isinstance(value, bool):
            raise ValueError(f"signals.{key} must be boolean")
        cfg[key] = value
    if cfg["signal_mode"] == "REJECTION":
        cfg["signal_mode"] = "REJECTION_INNER"
    if cfg["signal_mode"] not in SIGNAL_MODES or cfg["rearm_mode"] not in REARM_MODES:
        raise ValueError("Invalid signal or rearm mode")
    for field, options in (("signal_allowed_states", ("FORMING", "CONFIRMED")),
                           ("allowed_health_states", HEALTH_STATES),
                           ("allowed_forming_health_states", HEALTH_STATES)):
        states = cfg[field]
        if isinstance(states, str):
            states = [state.strip() for state in states.split(",") if state.strip()]
        if not isinstance(states, (list, tuple)) or not states or any(state not in options for state in states):
            raise ValueError(f"Select valid states for {field}")
        cfg[field] = list(dict.fromkeys(states))
    for key, minimum in (("max_rejection_bars", 0), ("signal_snapshot_display_bars", 1),
                         ("min_bars_between_signals", 0), *((key, 1) for key in HEALTH_INTS)):
        cfg[key] = int(cfg[key])
        if cfg[key] < minimum:
            raise ValueError(f"signals.{key} must be >= {minimum}")
    for key in ("min_rejection_distance_atr", "rearm_distance_atr",
                "mid_touch_tolerance_atr", "max_entry_distance_atr", *CANDLE_FILTERS,
                "rearm_channel_fraction", "health_max_slope_ratio", *HEALTH_RATIOS, *HEALTH_WEIGHTS):
        value = cfg[key]
        if key in CANDLE_FILTERS and (value is None or value == ""):
            cfg[key] = None
            continue
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"signals.{key} must be finite and nonnegative")
        if key.endswith("close_position") or key in ("min_shadow_to_range", "rearm_channel_fraction", *HEALTH_RATIOS):
            if value > 1:
                raise ValueError(f"signals.{key} must be between 0 and 1")
        cfg[key] = value
    if (cfg["health_max_slope_ratio"] < 1 or cfg["health_weakening_threshold"] > cfg["health_healthy_threshold"]
            or not any(cfg[key] > 0 for key in HEALTH_WEIGHTS)):
        raise ValueError("Invalid Trend Health thresholds or weights")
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


@dataclass(frozen=True)
class Rearm:
    version: object
    signal_index: int | None = None
    signal_price: float | None = None
    required_distance: float | None = None


def rearm_distance(width, atr, cfg):
    if width <= 0 or not math.isfinite(atr) or atr <= 0:
        return None
    atr_distance = atr * cfg["rearm_distance_atr"]
    if not cfg["enable_adaptive_rearm"] or cfg["rearm_mode"] == "ATR":
        return atr_distance
    width_distance = width * cfg["rearm_channel_fraction"]
    return width_distance if cfg["rearm_mode"] == "CHANNEL_WIDTH" else max(atr_distance, width_distance)


def _health_context(row):
    return {key: row.get(key) for key in ("health_score", "health_state", *SCORE_FIELDS,
                                          "structure_strength", "consecutive_structure_violations")}


def detect_signals(candles: pd.DataFrame, history: pd.DataFrame, versions: list,
                   config: dict, atr_period: int, calculation_end: int | None = None, *,
                   health: dict | None = None):
    cfg = validate_signal_config(config)
    signals, events = [], []
    if not cfg["signal_enabled"]:
        return signals, events
    mode = cfg["signal_mode"]
    end = len(candles) if calculation_end is None else calculation_end
    frame = candles.sort_values("timestamp").head(end).reset_index(drop=True)
    atr = _atr(frame, atr_period)
    by_id = {v.version_id: v for v in versions}
    if health is None:
        health, _ = assess_trend_health(frame, history, versions, None, atr, cfg)
    pending = rearm = None
    last_signal = None
    correction_sign = None

    for i in range(1, len(frame)):
        previous, current = history.iloc[i - 1], history.iloc[i]
        pre = by_id.get(int(previous.version_id)) if pd.notna(previous.version_id) else None
        active = by_id.get(int(current.version_id)) if pd.notna(current.version_id) else None
        bounds = geometry(pre, i) if pre is not None else None
        confirmed = (
            pre is not None and active is not None and pre.direction in ("UP", "DOWN")
            and previous.state == current.state and current.state in cfg["signal_allowed_states"]
            and getattr(pre, "structure_start_index", None) == getattr(active, "structure_start_index", None)
            and bool(previous.valid) and bool(current.valid)
            and pd.notna(current.channel_id) and int(current.channel_id) == pre.channel_id
            and _valid_bounds(bounds)
            and (active is pre or _valid_bounds(geometry(active, i)))
        )
        bar = frame.iloc[i]
        atr_now = float(atr[i])

        context = _health_context(health.get(i, {}))
        allowed_health = cfg["allowed_forming_health_states" if current.state == "FORMING" else "allowed_health_states"]
        health_pass = not cfg["enable_trend_health_filter"] or context["health_state"] in allowed_health
        if last_signal is not None and (current.channel_id != last_signal["channel_id"] or current.state == "COMPLETED"):
            last_signal = None
            correction_sign = None
        if rearm is not None:
            snapshot = rearm.version
            adaptive = cfg["enable_adaptive_rearm"] and rearm.signal_index is not None
            if current.channel_id != snapshot.channel_id or current.state == "COMPLETED" or (not adaptive and not confirmed):
                if adaptive:
                    events.append({"event": "REARM_RESET", "index": i, "time": str(bar.timestamp),
                                   "channel_id": snapshot.channel_id, "version_id": snapshot.version_id,
                                   "reason": "CHANNEL_ENDED_OR_CHANGED"})
                rearm = None
            else:
                sign = 1 if snapshot.direction == "UP" else -1
                side = "LONG" if sign == 1 else "SHORT"
                projected = geometry(snapshot, i)
                inner, _, _ = _zone(projected, side)
                width = projected["upper_inner"] - projected["lower_inner"]
                distance = rearm.required_distance if adaptive else rearm_distance(
                    width, atr_now, {**cfg, "enable_adaptive_rearm": False})
                ready = False
                level = movement = None
                if distance is not None and (not adaptive or _valid_bounds(projected)):
                    level = inner + sign * distance
                    ready = confirmed and sign * (bar.close - level) >= 0
                    if adaptive:
                        movement = sign * (bar.close - rearm.signal_price)
                        level = sign * max(sign * level, sign * rearm.signal_price + distance)
                        ready &= (movement >= distance and movement > 0
                                  and i - rearm.signal_index >= cfg["min_bars_between_signals"])
                if adaptive or ready:
                    events.append({"event": "REARM_READY" if ready else "REARM_WAIT", "index": i,
                                   "time": str(bar.timestamp), "side": side, "channel_id": snapshot.channel_id,
                                   "version_id": snapshot.version_id, "price": float(bar.close),
                                   "rearm_level": level, "required_distance": distance, "price_movement": movement,
                                   "signal_index": rearm.signal_index, "projected_channel_width": width})
                if ready:
                    rearm = None
                    correction_sign = sign if adaptive and cfg["require_new_correction"] else None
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
            extreme = bar.low if sign == 1 else bar.high
            new_move = correction_sign is None or sign * (extreme - previous_close) < 0
            if not from_inside or not touched or not new_move or sign * (bar.open - outer) < 0:
                continue
            touch = {
                "event": "TOUCH", "index": i, "time": str(bar.timestamp),
                "channel_id": pre.channel_id, "version_id": pre.version_id, "side": side,
                "signal_mode": mode, "channel_state": current.state, "price": float(bar.low if sign == 1 else bar.high),
                "atr_at_touch": atr_now, **_coefficients(pre),
            }
            events.append(touch)
            pending = (pre, touch, bounds)
            correction_sign = None

        touch_version, touch, touch_bounds = pending
        side = touch["side"]
        sign = 1 if side == "LONG" else -1
        elapsed = i - touch["index"]
        version = touch_version if cfg["freeze_signal_channel_version"] else pre
        evaluated = geometry(version, i) if version is not None else None
        reason = None
        if touch["channel_state"] == "FORMING" and (
                current.channel_id != touch_version.channel_id or
                (active is not None and getattr(active, "structure_start_index", None) !=
                 getattr(touch_version, "structure_start_index", None))):
            reason = "FORMING_CANDIDATE_REPLACED"
        elif current.state not in cfg["signal_allowed_states"] or current.state != touch["channel_state"]:
            reason = "CHANNEL_NOT_CONFIRMED" if touch["channel_state"] == "CONFIRMED" else "CHANNEL_STATE_CHANGED"
        elif not confirmed or pre.channel_id != touch_version.channel_id or not _valid_bounds(evaluated):
            reason = "CHANNEL_CHANGED_OR_INVALID"
        else:
            zone = _zone(evaluated, side)
            inner, mid, outer = zone
            if cfg["cancel_on_zone_breakout"] and sign * (bar.close - outer) < 0:
                reason = "ZONE_BREAKOUT"
            elif not health_pass:
                reason = "TREND_HEALTH_FAILED"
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
                    width = evaluated["upper_inner"] - evaluated["lower_inner"]
                    required = rearm_distance(width, atr_now, cfg)
                    signal = {
                        **context, "filter_decision": "ACCEPTED", "rearm_mode": cfg["rearm_mode"] if cfg["enable_adaptive_rearm"] else "ATR",
                        "rearm_channel_width": width, "rearm_required_distance": required,
                        "bars_since_previous_signal": i - last_signal["signal_index"] if last_signal else None,
                        "price_distance_from_previous_signal": abs(float(bar.close) - last_signal["signal_price"]) if last_signal else None,
                        "channel_state_at_signal": current.state,
                        "structure_start_index": getattr(version, "structure_start_index", None),
                        "channel_age_bars": i - getattr(version, "structure_start_index", i),
                        "high_pivots_count": getattr(version, "high_pivots_count", None),
                        "low_pivots_count": getattr(version, "low_pivots_count", None),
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
                    last_signal = signal
                    events.append({"event": "SIGNAL_GENERATED", "index": i, "time": str(bar.timestamp),
                                   "channel_id": version.channel_id, "signal_id": signal["signal_id"],
                                   "side": side, "signal_mode": mode})
                    pending = None
                    if cfg["one_signal_per_touch"] or cfg["enable_adaptive_rearm"]:
                        rearm = Rearm(version, i, float(bar.close), required)
                        if cfg["enable_adaptive_rearm"]:
                            initial_level = None if required is None else sign * max(
                                sign * inner + required, sign * float(bar.close) + required)
                            events.append({"event": "REARM_STARTED", "index": i, "time": str(bar.timestamp),
                                           "side": side, "channel_id": version.channel_id, "version_id": version.version_id,
                                           "signal_index": i, "price": float(bar.close), "required_distance": required,
                                           "rearm_level": initial_level,
                                           "atr_at_signal": atr_now, "projected_channel_width": width, **_coefficients(version)})
        if reason is not None:
            events.append({"event": "CANCELLED", "index": i, "time": str(bar.timestamp),
                           "channel_id": touch_version.channel_id, "version_id": touch_version.version_id,
                           "side": side, "signal_mode": mode, "reason": reason, "touch_index": touch["index"],
                           "price": float(bar.close), **context})
            pending = None
            if reason != "TREND_HEALTH_FAILED":
                rearm = Rearm(touch_version)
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


FILTER_VARIANTS = {
    "BASELINE": (False, False),
    "TREND_HEALTH": (True, False),
    "ADAPTIVE_REARM": (False, True),
    "BOTH": (True, True),
}


def compare_signal_filters(frame, history, versions, cfg, atr_period, end, health):
    """Compare by channel, side and confirmation candle; evaluate excluded baseline entries."""
    runs = {}
    for name, (enabled_health, enabled_rearm) in FILTER_VARIANTS.items():
        overrides = {"enable_trend_health_filter": enabled_health, "enable_adaptive_rearm": enabled_rearm}
        runs[name] = detect_signals(frame, history, versions, {**cfg, **overrides},
                                    atr_period, end, health=health)
    def key(signal):
        return signal["channel_id"], signal["signal_type"], signal["signal_index"]

    baseline = runs["BASELINE"][0]
    keys_by_run = {name: {key(signal) for signal in signals} for name, (signals, _) in runs.items()}
    baseline_keys = keys_by_run["BASELINE"]
    baseline_eval = evaluate_signals(frame, baseline, cfg["evaluation_horizons"])
    comparisons, filtered = [], []
    for name, (signals, events) in runs.items():
        found = keys_by_run[name]
        removed = [signal for signal in baseline if key(signal) not in found]
        cancelled = {
            (event["channel_id"], event["side"], event["touch_index"]): event["index"]
            for event in events if event.get("reason") == "TREND_HEALTH_FAILED"
        }
        reasons = {}
        for signal in removed:
            i = signal["signal_index"]
            touch = signal["channel_id"], signal["signal_type"], signal["touch_index"]
            health_failed = (touch in cancelled and cancelled[touch] <= i)
            non_health_run = "ADAPTIVE_REARM" if FILTER_VARIANTS[name][1] else "BASELINE"
            health_failed |= FILTER_VARIANTS[name][0] and key(signal) in keys_by_run[non_health_run]
            reason = "TREND_HEALTH_FAILED" if health_failed else "ADAPTIVE_REARM"
            reasons[signal["signal_id"]] = reason
        evaluations = evaluate_signals(frame, signals, cfg["evaluation_horizons"])
        cohorts = (("ACCEPTED", signals, evaluations), ("FILTERED_BASELINE", removed, baseline_eval))
        for cohort, selected, evaluation in cohorts:
            for state in ("ALL", *HEALTH_STATES, "UNAVAILABLE"):
                subset = [s for s in selected if state == "ALL" or (s["health_state"] or "UNAVAILABLE") == state]
                intervals = [s["bars_since_previous_signal"] for s in subset if s["bars_since_previous_signal"] is not None]
                price_gaps = [s["price_distance_from_previous_signal"] for s in subset if s["price_distance_from_previous_signal"] is not None]
                for horizon in cfg["evaluation_horizons"]:
                    row = signal_statistics(subset, [], evaluation, horizon)[0]
                    reasons_count = None
                    if cohort == "FILTERED_BASELINE":
                        reasons_count = {reason: sum(reasons[s["signal_id"]] == reason for s in subset)
                                         for reason in ("TREND_HEALTH_FAILED", "ADAPTIVE_REARM")}
                    comparisons.append({
                        "configuration": name, "cohort": cohort, "health_state": state,
                        **{k: v for k, v in row.items() if k not in ("side", "touches", "cancelled", "touch_to_signal_pct")},
                        "mean_bars_between_signals": float(np.mean(intervals)) if intervals else None,
                        "mean_price_distance_between_signals": float(np.mean(price_gaps)) if price_gaps else None,
                        "filtered_count": len(subset) if cohort == "FILTERED_BASELINE" else None,
                        "additional_vs_baseline": sum(key(s) not in baseline_keys for s in subset) if cohort == "ACCEPTED" else None,
                        "health_failed": reasons_count["TREND_HEALTH_FAILED"] if reasons_count is not None else None,
                        "adaptive_rearm_excluded": reasons_count["ADAPTIVE_REARM"] if reasons_count is not None else None,
                    })
        for signal in removed:
            for eval_row in baseline_eval[baseline_eval.signal_id == signal["signal_id"]].to_dict("records"):
                filtered.append({**signal, **eval_row, "configuration": name, "filter_reason": reasons[signal["signal_id"]]})
    return comparisons, filtered
