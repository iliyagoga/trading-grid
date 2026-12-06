"""Causal, versioned market-structure channels over confirmed ZigZag pivots."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import numpy as np
import pandas as pd
from .regression_zones import geometry, interaction, residual_width, zone_half_width, ZONE_MODES, RESIDUAL_METRICS, TOUCH_MODES
from .stable_regression import stable_fit


@dataclass(frozen=True)
class ChannelVersion:
    version_id: int
    channel_id: int
    formed_index: int
    formed_at: str
    active_until_index: int  # exclusive; immutable object is replaced when closed
    direction: str
    state: str
    structure_start_index: int
    structure_start_time: str
    structure_violations: int
    high_pivots: list[dict]
    low_pivots: list[dict]
    high_weights: list[float]
    low_weights: list[float]
    k_high: float
    b_high: float
    r2_high: float | None
    weighted_r2_high: float | None
    rmse_high: float
    high_pivots_count: int
    k_low: float
    b_low: float
    r2_low: float | None
    weighted_r2_low: float | None
    rmse_low: float
    low_pivots_count: int
    regression_mode: str
    weight_decay: float
    crossing_index: float | None
    upper_zone_half_width: float = 0.0
    lower_zone_half_width: float = 0.0
    zone_mode: str = "ATR"
    zone_atr_multiplier: float = 0.0
    residual_metric: str = "MEDIAN_ABS"
    residual_scale: float = 1.0
    zone_atr_at_formation: float | None = None
    upper_pivots_inside_pct: float | None = None
    lower_pivots_inside_pct: float | None = None
    pivots_outside_zones: int = 0
    mean_zone_width_atr: float | None = None
    observed_zone_metrics: dict | None = None
    stability_high: dict | None = None
    stability_low: dict | None = None
    baseline_high: dict | None = None
    baseline_low: dict | None = None
    data_loss_high: float | None = None
    data_loss_low: float | None = None

    def as_record(self) -> dict:
        record = asdict(self)
        record.update(slope_high=self.k_high, intercept_high=self.b_high,
                      slope_low=self.k_low, intercept_low=self.b_low,
                      upper_mid={"slope": self.k_high, "intercept": self.b_high},
                      lower_mid={"slope": self.k_low, "intercept": self.b_low},
                      upper_inner={"slope": self.k_high, "intercept": self.b_high - self.upper_zone_half_width},
                      upper_outer={"slope": self.k_high, "intercept": self.b_high + self.upper_zone_half_width},
                      lower_inner={"slope": self.k_low, "intercept": self.b_low + self.lower_zone_half_width},
                      lower_outer={"slope": self.k_low, "intercept": self.b_low - self.lower_zone_half_width},
                      upper_zone_width=2 * self.upper_zone_half_width,
                      lower_zone_width=2 * self.lower_zone_half_width)
        return record


HISTORY_COLUMNS = ["timestamp", "index", "version_id", "channel_id", "direction", "state", "structure_start_index", "valid", "upper", "lower", "k_high", "b_high", "r2_high", "weighted_r2_high", "rmse_high", "high_pivots_count", "k_low", "b_low", "r2_low", "weighted_r2_low", "rmse_low", "low_pivots_count", "upper_inner", "upper_outer", "lower_inner", "lower_outer", "upper_zone_state", "lower_zone_state", "upper_zone_touch", "lower_zone_touch", "upper_zone_breakout", "lower_zone_breakout"]


def _atr(candles: pd.DataFrame, period: int) -> np.ndarray:
    frame = candles.sort_values("timestamp").reset_index(drop=True)
    close = pd.to_numeric(frame.close)
    high = pd.to_numeric(frame.high)
    low = pd.to_numeric(frame.low)
    previous = close.shift(1)
    tr = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean().to_numpy(dtype=float)


def classify_pivots(candles: pd.DataFrame, pivots: pd.DataFrame, atr_period: int = 14, equal_pivot_atr_tolerance: float = 0.2) -> pd.DataFrame:
    if atr_period < 1 or not np.isfinite(equal_pivot_atr_tolerance) or equal_pivot_atr_tolerance < 0:
        raise ValueError("invalid ATR classification settings")
    frame = pivots.sort_values("confirmed_index").reset_index(drop=True).copy()
    if frame.empty:
        frame["classification"] = pd.Series(dtype=str)
        frame["atr_at_confirmation"] = pd.Series(dtype=float)
        return frame
    atr = _atr(candles, atr_period)
    previous: dict[str, float] = {}
    labels, atr_values = [], []
    for row in frame.itertuples(index=False):
        kind = str(row.kind)
        if kind not in ("HIGH", "LOW"):
            raise ValueError(f"unknown pivot kind: {kind}")
        confirmed = int(row.confirmed_index)
        if confirmed < 0 or confirmed >= len(atr):
            raise ValueError("pivot confirmation outside candles")
        current_atr = float(atr[confirmed])
        tolerance = equal_pivot_atr_tolerance * current_atr if np.isfinite(current_atr) else 0.0
        price = float(row.price)
        old = previous.get(kind)
        if old is None:
            label = ""
        elif abs(price - old) <= tolerance:
            label = "EQH" if kind == "HIGH" else "EQL"
        elif kind == "HIGH":
            label = "HH" if price > old else "LH"
        else:
            label = "HL" if price > old else "LL"
        previous[kind] = price
        labels.append(label)
        atr_values.append(current_atr)
    frame["classification"] = labels
    frame["atr_at_confirmation"] = atr_values
    return frame


def fit_regression(pivots: list[dict], decay: float = 0.9) -> dict:
    """Weighted regression; quality R² is unavailable for only two points."""
    if len(pivots) < 2 or not 0 < decay <= 1:
        raise ValueError("invalid regression settings")
    x = np.array([p["index"] for p in pivots], dtype=float)
    y = np.array([p["price"] for p in pivots], dtype=float)
    weights = np.array([decay ** (len(pivots) - 1 - i) for i in range(len(pivots))], dtype=float)
    # Centering the actual candle indices avoids loss of precision on long histories.
    x_mean = float(np.average(x, weights=weights))
    y_mean = float(np.average(y, weights=weights))
    denominator = float(np.sum(weights * (x - x_mean) ** 2))
    if denominator <= 0:
        raise ValueError("pivot candle indices must differ")
    slope = float(np.sum(weights * (x - x_mean) * (y - y_mean)) / denominator)
    intercept = y_mean - slope * x_mean
    residuals = y - (slope * x + intercept)
    sse = float(np.sum(residuals ** 2))
    weighted_sse = float(np.sum(weights * residuals ** 2))
    unweighted_total = float(np.sum((y - y.mean()) ** 2))
    weighted_total = float(np.sum(weights * (y - y_mean) ** 2))
    r2 = None if len(x) == 2 else (1 - sse / unweighted_total if unweighted_total > 1e-12 else (1.0 if sse < 1e-12 else 0.0))
    weighted_r2 = None if len(x) == 2 else (1 - weighted_sse / weighted_total if weighted_total > 1e-12 else (1.0 if weighted_sse < 1e-12 else 0.0))
    return {"slope": slope, "intercept": intercept, "r2": r2, "weighted_r2": weighted_r2,
            "rmse": math.sqrt(sse / len(x)), "count": len(x), "weights": weights.tolist(),
            "data_loss": weighted_sse / float(weights.sum())}


def _pivot_record(pivot: dict) -> dict:
    return {"kind": str(pivot["kind"]), "index": int(pivot["index"]), "price": float(pivot["price"]),
            "pivot_time": str(pivot.get("pivot_time", "")), "confirmed_index": int(pivot["confirmed_index"]),
            "confirmed_at": str(pivot.get("confirmed_at", "")), "classification": str(pivot["classification"])}


def _structure_suffix(confirmed: list[dict], direction: str, current_index: int, max_violations: int, max_lookback_bars: int | None) -> tuple[list[dict], int, int] | None:
    supports = {"UP": {"HH", "HL"}, "DOWN": {"LH", "LL"}}[direction]
    opposites = {"UP": {"LH", "LL"}, "DOWN": {"HH", "HL"}}[direction]
    selected = []
    violations = 0
    for pivot in reversed(confirmed):
        if max_lookback_bars is not None and pivot["index"] < current_index - max_lookback_bars:
            break
        if pivot["classification"] in opposites:
            if violations >= max_violations:
                break
            violations += 1
        selected.append(pivot)
    selected.reverse()
    supporting_kinds = {p["kind"] for p in selected if p["classification"] in supports}
    if supporting_kinds != {"HIGH", "LOW"}:
        return None
    return selected, violations, sum(p["classification"] in supports for p in selected)


def crossing_index(version: ChannelVersion) -> float | None:
    gap = (version.k_high - version.k_low) * version.formed_index + version.b_high - version.b_low - version.upper_zone_half_width - version.lower_zone_half_width
    slope_gap = version.k_high - version.k_low
    if gap <= 0:
        return float(version.formed_index)
    if slope_gap < 0:
        return float(version.formed_index + gap / -slope_gap)
    return None


def build_channel_state(candles: pd.DataFrame, pivots: pd.DataFrame, min_high_pivots: int = 3, min_low_pivots: int = 3,
                        max_structure_violations: int = 1, equal_pivot_atr_tolerance: float = 0.2,
                        max_lookback_bars: int | None = None, atr_period: int = 14,
                        weight_decay: float = 0.9,
                        forming_min_high_pivots: int = 2, forming_min_low_pivots: int = 2,
                        zone_mode: str = "HYBRID", zone_atr_multiplier: float = 0.25,
                        residual_metric: str = "MEDIAN_ABS", residual_scale: float = 1.0,
                        touch_mode: str = "wick_touch", breakout_atr_tolerance: float = 0.2,
                        regression_mode: str = "WLS", stability_lambda: float = 1.0,
                        stability_anchor_count: int = 30, stability_anchor_weight_start: float = 2.0,
                        stability_anchor_weight_end: float = 0.5, enable_geometry_constraints: bool = True,
                        max_origin_shift_atr: float = 0.5, max_historical_shift_atr: float = 1.0,
                        max_slope_change_atr: float | None = None) -> tuple[list[ChannelVersion], pd.DataFrame]:
    if min_high_pivots < 3 or min_low_pivots < 3 or forming_min_high_pivots < 2 or forming_min_low_pivots < 2 or forming_min_high_pivots > min_high_pivots or forming_min_low_pivots > min_low_pivots:
        raise ValueError("invalid forming/confirmed pivot counts")
    if max_structure_violations < 0 or (max_lookback_bars is not None and max_lookback_bars < 1) or not 0 < weight_decay <= 1:
        raise ValueError("invalid channel settings")
    if zone_mode not in ZONE_MODES or residual_metric not in RESIDUAL_METRICS or touch_mode not in TOUCH_MODES or any(not np.isfinite(x) or x < 0 for x in (zone_atr_multiplier, residual_scale, breakout_atr_tolerance)):
        raise ValueError("invalid zone settings")
    if regression_mode not in ("WLS", "STABLE_WLS") or stability_anchor_count < 2 or any(not np.isfinite(x) or x < 0 for x in (stability_lambda, max_origin_shift_atr, max_historical_shift_atr)) or any(not np.isfinite(x) or x <= 0 for x in (stability_anchor_weight_start, stability_anchor_weight_end)) or (max_slope_change_atr is not None and (not np.isfinite(max_slope_change_atr) or max_slope_change_atr < 0)):
        raise ValueError("invalid stable regression settings")
    ordered = candles.sort_values("timestamp").reset_index(drop=True)
    atr_values = _atr(ordered, atr_period)
    times = pd.to_datetime(ordered.timestamp, utc=True)
    events = classify_pivots(ordered, pivots, atr_period, equal_pivot_atr_tolerance).to_dict("records")
    confirmed: list[dict] = []
    versions: list[ChannelVersion] = []
    rows = []
    cursor = 0
    active: ChannelVersion | None = None
    active_channel_id: int | None = None
    previous_direction: str | None = None
    channel_sequence = 0

    def close_active(i: int) -> None:
        nonlocal active
        if active is not None:
            versions[-1] = replace(active, active_until_index=i)
            active = None

    for i, timestamp in enumerate(times):
        if active is not None and active.crossing_index is not None and i >= active.crossing_index - 1e-12:
            close_active(i)
            active_channel_id = None
        while cursor < len(events) and int(events[cursor]["confirmed_index"]) <= i:
            previous_version = active
            confirmed.append(_pivot_record(events[cursor]))
            cursor += 1
            candidates = {direction: _structure_suffix(confirmed, direction, i, max_structure_violations, max_lookback_bars)
                          for direction in ("UP", "DOWN")}
            if previous_direction is not None and candidates[previous_direction] is not None:
                direction = previous_direction
            else:
                viable = [(direction, candidate) for direction, candidate in candidates.items() if candidate is not None]
                direction = max(viable, key=lambda item: (len(item[1][0]), item[1][2]))[0] if viable else None
            close_active(i)
            if direction is None:
                previous_direction = None
                active_channel_id = None
                continue
            selected, violations, _ = candidates[direction]
            highs = [p for p in selected if p["kind"] == "HIGH"]
            lows = [p for p in selected if p["kind"] == "LOW"]
            if previous_direction is not None and direction != previous_direction:
                active_channel_id = None
            previous_direction = direction
            if len(highs) < forming_min_high_pivots or len(lows) < forming_min_low_pivots:
                active_channel_id = None
                continue
            start_index = min(p["index"] for p in selected)
            if previous_version is not None and previous_version.structure_start_index != start_index:
                active_channel_id = None
            previous_fit = previous_version if active_channel_id == getattr(previous_version, "channel_id", None) else None
            atr_now = float(atr_values[i])
            baseline_high = fit_regression(highs, weight_decay)
            baseline_low = fit_regression(lows, weight_decay)
            if regression_mode == "STABLE_WLS" and previous_fit is not None:
                high_fit = stable_fit(highs, weight_decay, (previous_fit.k_high, previous_fit.b_high), start_index,
                                      previous_fit.formed_index, atr_now, stability_lambda, stability_anchor_count,
                                      stability_anchor_weight_start, stability_anchor_weight_end, enable_geometry_constraints,
                                      max_origin_shift_atr, max_historical_shift_atr, max_slope_change_atr)
                low_fit = stable_fit(lows, weight_decay, (previous_fit.k_low, previous_fit.b_low), start_index,
                                     previous_fit.formed_index, atr_now, stability_lambda, stability_anchor_count,
                                     stability_anchor_weight_start, stability_anchor_weight_end, enable_geometry_constraints,
                                     max_origin_shift_atr, max_historical_shift_atr, max_slope_change_atr)
            else:
                high_fit, low_fit = baseline_high, baseline_low
            upper_half = zone_half_width(zone_mode, atr_now, zone_atr_multiplier,
                                         residual_width(highs, high_fit["slope"], high_fit["intercept"], residual_metric), residual_scale)
            lower_half = zone_half_width(zone_mode, atr_now, zone_atr_multiplier,
                                         residual_width(lows, low_fit["slope"], low_fit["intercept"], residual_metric), residual_scale)
            gap_now = (high_fit["slope"] - low_fit["slope"]) * i + high_fit["intercept"] - low_fit["intercept"] - upper_half - lower_half
            gap_start = (high_fit["slope"] - low_fit["slope"]) * start_index + high_fit["intercept"] - low_fit["intercept"] - upper_half - lower_half
            if min(gap_now, gap_start) <= 0:
                active_channel_id = None
                continue
            if active_channel_id is None:
                channel_sequence += 1
                active_channel_id = channel_sequence
            state = "CONFIRMED" if len(highs) >= min_high_pivots and len(lows) >= min_low_pivots else "FORMING"
            high_inside = sum(abs(p["price"] - (high_fit["slope"] * p["index"] + high_fit["intercept"])) <= upper_half for p in highs)
            low_inside = sum(abs(p["price"] - (low_fit["slope"] * p["index"] + low_fit["intercept"])) <= lower_half for p in lows)
            width_atr = (upper_half + lower_half) / atr_now if np.isfinite(atr_now) and atr_now > 0 else None
            version = ChannelVersion(len(versions) + 1, active_channel_id, i, timestamp.isoformat(), len(ordered), direction, state,
                                     start_index, times.iloc[start_index].isoformat(), violations, highs.copy(), lows.copy(),
                                     high_fit["weights"], low_fit["weights"],
                                     high_fit["slope"], high_fit["intercept"], high_fit["r2"], high_fit["weighted_r2"], high_fit["rmse"], len(highs),
                                     low_fit["slope"], low_fit["intercept"], low_fit["r2"], low_fit["weighted_r2"], low_fit["rmse"], len(lows),
                                     regression_mode, weight_decay, None, upper_half, lower_half, zone_mode,
                                     zone_atr_multiplier, residual_metric, residual_scale,
                                     atr_now if np.isfinite(atr_now) else None,
                                     100 * high_inside / len(highs), 100 * low_inside / len(lows),
                                     len(highs) + len(lows) - high_inside - low_inside, width_atr,
                                     None,
                                     {k: v for k, v in high_fit.items() if k in ("data_loss", "stability_loss", "anchor_indices", "anchor_weights", "slope_change", "slope_change_atr", "origin_shift_atr", "end_shift_atr", "mean_historical_shift_atr", "max_historical_shift_atr")} if previous_fit is not None and regression_mode == "STABLE_WLS" else None,
                                     {k: v for k, v in low_fit.items() if k in ("data_loss", "stability_loss", "anchor_indices", "anchor_weights", "slope_change", "slope_change_atr", "origin_shift_atr", "end_shift_atr", "mean_historical_shift_atr", "max_historical_shift_atr")} if previous_fit is not None and regression_mode == "STABLE_WLS" else None,
                                     {"slope": baseline_high["slope"], "intercept": baseline_high["intercept"]},
                                     {"slope": baseline_low["slope"], "intercept": baseline_low["intercept"]},
                                     high_fit["data_loss"], low_fit["data_loss"])
            active = replace(version, crossing_index=crossing_index(version))
            versions.append(active)
        if active is None:
            rows.append({"timestamp": timestamp, "index": i, "version_id": np.nan, "channel_id": np.nan, "direction": "", "state": "UNDEFINED", "structure_start_index": np.nan,
                         "valid": False, "upper": np.nan, "lower": np.nan, "k_high": np.nan, "b_high": np.nan,
                         "r2_high": np.nan, "weighted_r2_high": np.nan, "rmse_high": np.nan, "high_pivots_count": np.nan,
                         "k_low": np.nan, "b_low": np.nan, "r2_low": np.nan, "weighted_r2_low": np.nan, "rmse_low": np.nan, "low_pivots_count": np.nan})
            continue
        upper = active.k_high * i + active.b_high
        lower = active.k_low * i + active.b_low
        bounds = geometry(active, i)
        atr_now = float(atr_values[i])
        tolerance = breakout_atr_tolerance * atr_now if np.isfinite(atr_now) else 0.0
        event = interaction(ordered.iloc[i], bounds, touch_mode, tolerance)
        rows.append({"timestamp": timestamp, "index": i, "version_id": active.version_id, "channel_id": active.channel_id,
                     "direction": active.direction, "state": active.state, "structure_start_index": active.structure_start_index,
                     "valid": True, "upper": upper, "lower": lower,
                     "k_high": active.k_high, "b_high": active.b_high, "r2_high": active.r2_high,
                     "weighted_r2_high": active.weighted_r2_high, "rmse_high": active.rmse_high, "high_pivots_count": active.high_pivots_count,
                     "k_low": active.k_low, "b_low": active.b_low, "r2_low": active.r2_low,
                     "weighted_r2_low": active.weighted_r2_low, "rmse_low": active.rmse_low, "low_pivots_count": active.low_pivots_count,
                     "upper_inner": bounds["upper_inner"], "upper_outer": bounds["upper_outer"],
                     "lower_inner": bounds["lower_inner"], "lower_outer": bounds["lower_outer"],
                     "upper_zone_state": event["upper_state"], "lower_zone_state": event["lower_state"],
                     "upper_zone_touch": event["upper_touch"], "lower_zone_touch": event["lower_touch"],
                     "upper_zone_breakout": event["upper_breakout"], "lower_zone_breakout": event["lower_breakout"]})
    history = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    enriched = []
    for version in versions:
        period = history.iloc[version.formed_index:version.active_until_index]
        count = len(period)
        upper_flags = period.upper_zone_touch.eq(True)
        lower_flags = period.lower_zone_touch.eq(True)
        upper_touch = int(upper_flags.sum())
        lower_touch = int(lower_flags.sum())
        upper_events = int((upper_flags & ~upper_flags.shift(fill_value=False)).sum())
        lower_events = int((lower_flags & ~lower_flags.shift(fill_value=False)).sum())
        upper_breakout = int(period.upper_zone_breakout.eq(True).sum())
        lower_breakout = int(period.lower_zone_breakout.eq(True).sum())
        enriched.append(replace(version, observed_zone_metrics={
            "observed_candles": count,
            "zone_interaction_pct": 100 * int((upper_flags | lower_flags).sum()) / count if count else None,
            "upper_touch_candles": upper_touch, "lower_touch_candles": lower_touch,
            "upper_touch_events": upper_events, "lower_touch_events": lower_events,
            "upper_breakout_candles": upper_breakout, "lower_breakout_candles": lower_breakout}))
    return enriched, history


def summarize_channels(versions: list[ChannelVersion], candle_count: int) -> list[dict]:
    groups: dict[int, list[ChannelVersion]] = {}
    for version in versions:
        groups.setdefault(version.channel_id, []).append(version)
    rows = []
    for channel_id, group in groups.items():
        first, last = group[0], group[-1]
        forming = next((v.formed_index for v in group if v.state == "FORMING"), first.formed_index)
        confirmed = next((v.formed_index for v in group if v.state == "CONFIRMED"), None)
        rows.append({"channel_id": channel_id, "direction": first.direction, "state": last.state,
                     "structure_start_index": first.structure_start_index, "forming_at_index": forming,
                     "confirmed_at_index": confirmed, "invalidated_at_index": last.active_until_index if last.active_until_index < candle_count else None,
                     "duration_bars": last.active_until_index - first.formed_index,
                     "forming_delay_bars": forming - first.structure_start_index,
                     "confirmation_delay_bars": confirmed - first.structure_start_index if confirmed is not None else None,
                     "high_pivots": last.high_pivots, "low_pivots": last.low_pivots,
                     "version_ids": [v.version_id for v in group],
                     "versions": [v.as_record() for v in group]})
    return rows


def build_channel(candles: pd.DataFrame, pivots: pd.DataFrame, min_high_pivots: int = 3, min_low_pivots: int = 3,
                  max_structure_violations: int = 1, equal_pivot_atr_tolerance: float = 0.2,
                  max_lookback_bars: int | None = None, atr_period: int = 14, weight_decay: float = 0.9,
                  forming_min_high_pivots: int = 2, forming_min_low_pivots: int = 2, **zone_settings) -> pd.DataFrame:
    return build_channel_state(candles, pivots, min_high_pivots, min_low_pivots, max_structure_violations,
                               equal_pivot_atr_tolerance, max_lookback_bars, atr_period, weight_decay,
                               forming_min_high_pivots, forming_min_low_pivots, **zone_settings)[1]
