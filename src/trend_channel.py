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
    breakout_started_at_index: int | None = None
    completed_at_index: int | None = None
    breakout_direction: str | None = None
    breakout_reason: str | None = None
    breakout_atr: float | None = None
    breakout_max_distance: float = 0.0
    breakout_consecutive_closes: int = 0
    breakout_snapshot: dict | None = None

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


HISTORY_COLUMNS = ["timestamp", "index", "version_id", "channel_id", "direction", "state", "structure_start_index", "valid", "upper", "lower", "k_high", "b_high", "r2_high", "weighted_r2_high", "rmse_high", "high_pivots_count", "k_low", "b_low", "r2_low", "weighted_r2_low", "rmse_low", "low_pivots_count", "upper_inner", "upper_outer", "lower_inner", "lower_outer", "upper_zone_state", "lower_zone_state", "upper_zone_touch", "lower_zone_touch", "upper_zone_breakout", "lower_zone_breakout", "breakout_started_at_index", "completed_at_index", "breakout_direction", "breakout_consecutive_closes", "breakout_max_distance"]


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


def _structure_candidates(confirmed: list[dict], direction: str, current_index: int, max_violations: int,
                      max_lookback_bars: int | None, excluded_starts: set[int] | None = None, rejected: list | None = None):
    """Find the earliest causally established trend, starting at its turning pivot.

    The seed may be unclassified (or countertrend), but it cannot itself
    establish direction. The next alternating HIGH/LOW pair must establish
    HH+HL or LL+LH before any violation allowance becomes available.
    """
    supports = {"UP": {"HH", "HL"}, "DOWN": {"LH", "LL"}}[direction]
    opposites = {"UP": {"LH", "LL"}, "DOWN": {"HH", "HL"}}[direction]
    seed_kind = "LOW" if direction == "UP" else "HIGH"
    expected = (("HIGH", "HH"), ("LOW", "HL")) if direction == "UP" else (("LOW", "LL"), ("HIGH", "LH"))
    available = [p for p in confirmed if max_lookback_bars is None or p["index"] >= current_index - max_lookback_bars]
    for seed_index, seed in enumerate(available):
        if seed["kind"] != seed_kind or (excluded_starts is not None and seed["index"] in excluded_starts):
            continue
        selected = available[seed_index:]
        stage = 0
        violations = 0
        valid = True
        for pivot in selected[1:]:
            if stage < 2:
                if (pivot["kind"], pivot["classification"]) != expected[stage]:
                    valid = False
                    break
                stage += 1
            elif pivot["classification"] in opposites:
                violations += 1
                if violations > max_violations:
                    valid = False
                    break
        if valid and stage == 2:
            yield selected, violations, sum(p["classification"] in supports for p in selected[1:])
        elif rejected is not None:
            rejected.append((selected, violations, "STRUCTURE_VIOLATIONS" if stage == 2 else "SEED_NOT_ESTABLISHED"))


def _structure_suffix(confirmed, direction, current_index, max_violations, max_lookback_bars, excluded_starts=None):
    return next(_structure_candidates(confirmed, direction, current_index, max_violations,
                                      max_lookback_bars, excluded_starts), None)


CANDIDATE_WEIGHTS = {"structure": .35, "fit": .25, "sample": .15, "position": .15, "shape": .10}



def crossing_index(version: ChannelVersion) -> float | None:
    gap = (version.k_high - version.k_low) * version.formed_index + version.b_high - version.b_low - version.upper_zone_half_width - version.lower_zone_half_width
    slope_gap = version.k_high - version.k_low
    if gap <= 0:
        return float(version.formed_index)
    if slope_gap < 0:
        return float(version.formed_index + gap / -slope_gap)
    return None


def directional_slopes_valid(direction: str, high_slope: float, low_slope: float,
                             atr: float, structure_bars: int) -> bool:
    """Allow only negligible countertrend drift; a trend needs coherent boundaries."""
    tolerance = 0.05 * atr / max(1, structure_bars) if np.isfinite(atr) and atr > 0 else 0.0
    if direction == "DOWN":
        return high_slope <= tolerance and low_slope <= tolerance
    if direction == "UP":
        return high_slope >= -tolerance and low_slope >= -tolerance
    raise ValueError("unknown direction")


def channel_geometry_valid(direction: str, high_fit: dict, low_fit: dict, start: int, end: int,
                           atr: float, upper_half: float, lower_half: float,
                           horizon: int = 24, min_width_atr: float = 0.25,
                           max_slope_ratio: float = 5.0) -> bool:
    """Check a candidate without changing the underlying market structure."""
    high_slope, low_slope = high_fit["slope"], low_fit["slope"]
    if not directional_slopes_valid(direction, high_slope, low_slope, atr, end - start):
        return False
    magnitudes = sorted((abs(high_slope), abs(low_slope)))
    if magnitudes[0] <= 1e-12 or magnitudes[1] / magnitudes[0] > max_slope_ratio:
        return False
    minimum = min_width_atr * atr if np.isfinite(atr) and atr > 0 else 0.0
    for index in (start, end, end + horizon):
        gap = (high_slope - low_slope) * index + high_fit["intercept"] - low_fit["intercept"] - upper_half - lower_half
        if gap <= minimum:
            return False
    return True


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
                        max_slope_change_atr: float | None = None,
                        breakout_confirmation_bars: int = 3, breakout_distance_atr: float = 1.0,
                        freeze_channel_during_breakout: bool = True,
                        calculation_end: int | None = None,
                        geometry_horizon_bars: int = 24, min_channel_width_atr: float = 0.25,
                        max_channel_slope_ratio: float = 5.0, *,
                        parallel_candidates: bool = False, candidate_weights: dict | None = None,
                        max_breakout_pending_bars: int | None = None,
                        diagnostics: dict | None = None, classified_pivots: pd.DataFrame | None = None,
                        precomputed_atr=None) -> tuple[list[ChannelVersion], pd.DataFrame]:
    if min_high_pivots < 3 or min_low_pivots < 3 or forming_min_high_pivots < 2 or forming_min_low_pivots < 2 or forming_min_high_pivots > min_high_pivots or forming_min_low_pivots > min_low_pivots:
        raise ValueError("invalid forming/confirmed pivot counts")
    if max_structure_violations < 0 or (max_lookback_bars is not None and max_lookback_bars < 1) or not 0 < weight_decay <= 1:
        raise ValueError("invalid channel settings")
    if zone_mode not in ZONE_MODES or residual_metric not in RESIDUAL_METRICS or touch_mode not in TOUCH_MODES or any(not np.isfinite(x) or x < 0 for x in (zone_atr_multiplier, residual_scale, breakout_atr_tolerance)):
        raise ValueError("invalid zone settings")
    if regression_mode not in ("WLS", "STABLE_WLS") or stability_anchor_count < 2 or any(not np.isfinite(x) or x < 0 for x in (stability_lambda, max_origin_shift_atr, max_historical_shift_atr)) or any(not np.isfinite(x) or x <= 0 for x in (stability_anchor_weight_start, stability_anchor_weight_end)) or (max_slope_change_atr is not None and (not np.isfinite(max_slope_change_atr) or max_slope_change_atr < 0)):
        raise ValueError("invalid stable regression settings")
    if breakout_confirmation_bars < 1 or not np.isfinite(breakout_distance_atr) or breakout_distance_atr < 0 or not isinstance(freeze_channel_during_breakout, bool):
        raise ValueError("invalid breakout settings")
    if geometry_horizon_bars < 0 or not np.isfinite(min_channel_width_atr) or min_channel_width_atr < 0 or not np.isfinite(max_channel_slope_ratio) or max_channel_slope_ratio < 1:
        raise ValueError("invalid channel geometry settings")
    ordered = candles.sort_values("timestamp").reset_index(drop=True)
    calculation_end = len(ordered) if calculation_end is None else min(calculation_end, len(ordered))
    if calculation_end < 1:
        raise ValueError("calculation_end")
    atr_values = _atr(ordered, atr_period) if precomputed_atr is None else precomputed_atr
    times = pd.to_datetime(ordered.timestamp, utc=True)
    if classified_pivots is None:
        classified_pivots = classify_pivots(ordered, pivots, atr_period, equal_pivot_atr_tolerance)
    events = classified_pivots.to_dict("records")
    weights = {**CANDIDATE_WEIGHTS, **(candidate_weights or {})}
    candidates_log = None if diagnostics is None else diagnostics.setdefault("candidates", [])
    breakout_log = None if diagnostics is None else diagnostics.setdefault("breakouts", [])
    if max_breakout_pending_bars is not None and max_breakout_pending_bars < 1:
        raise ValueError("max_breakout_pending_bars must be positive")
    confirmed: list[dict] = []
    versions: list[ChannelVersion] = []
    rows = []
    cursor = 0
    active: ChannelVersion | None = None
    last_valid: ChannelVersion | None = None
    active_channel_id: int | None = None
    channel_sequence = 0
    runtime_state = "SEARCHING"
    pending_snapshot: ChannelVersion | None = None
    pending_started: int | None = None
    pending_direction: str | None = None
    pending_count = 0
    pending_max_distance = 0.0
    pending_atr: float | None = None
    breakout_sustained = False
    retired_seeds: dict[str, set[int]] = {"UP": set(), "DOWN": set()}

    def close_active(i: int) -> None:
        nonlocal active
        if active is not None:
            versions[-1] = replace(active, active_until_index=i)
            active = None

    def finish_previous(version: ChannelVersion | None, i: int, reason: str) -> None:
        if version is not None and versions and versions[-1].version_id == version.version_id:
            versions[-1] = replace(versions[-1], completed_at_index=i,
                                   breakout_reason=reason, active_until_index=min(versions[-1].active_until_index, i))
            retired_seeds[version.direction].add(version.structure_start_index)

    def reset_pending():
        nonlocal pending_snapshot, pending_started, pending_direction, pending_count, pending_max_distance, pending_atr, breakout_sustained
        pending_snapshot = pending_started = pending_direction = pending_atr = None
        pending_count = 0
        pending_max_distance = 0.
        breakout_sustained = False

    def retire(i, reason):
        nonlocal last_valid, active_channel_id, runtime_state
        previous = active or last_valid
        close_active(i)
        finish_previous(previous, i, reason)
        last_valid = None
        active_channel_id = None
        runtime_state = "SEARCHING"
        reset_pending()

    def evaluate_candidate(direction, selected, violations, supporting, i, previous_fit=None):
        highs = [p for p in selected if p["kind"] == "HIGH"]
        lows = [p for p in selected if p["kind"] == "LOW"]
        start = selected[0]["index"]
        record = {"index": i, "time": times.iloc[i].isoformat(), "direction": direction,
                  "structure_start_index": start, "age_bars": i - start, "violations": violations,
                  "high_count": len(highs), "low_count": len(lows), "geometry_valid": None,
                  "structure_strength": supporting / max(len(selected) - 1, 1),
                  "confirmation_reason": None, "reason": None, "selected": False,
                  "phase": "ADAPTATION" if previous_fit is not None else "SEARCH"}
        can_confirm = len(highs) >= min_high_pivots and len(lows) >= min_low_pivots
        if not can_confirm:
            record["confirmation_reason"] = "INSUFFICIENT_CONFIRMED_PIVOTS"
        if len(highs) < forming_min_high_pivots or len(lows) < forming_min_low_pivots:
            record["reason"] = "INSUFFICIENT_FORMING_PIVOTS"
            return record, None
        atr = float(atr_values[i])
        baseline_high, baseline_low = fit_regression(highs, weight_decay), fit_regression(lows, weight_decay)
        high_fit, low_fit = baseline_high, baseline_low
        if regression_mode == "STABLE_WLS" and previous_fit is not None:
            def stabilize(points, previous):
                return stable_fit(points, weight_decay, previous, start, previous_fit.formed_index,
                                  atr, stability_lambda, stability_anchor_count, stability_anchor_weight_start,
                                  stability_anchor_weight_end, enable_geometry_constraints, max_origin_shift_atr,
                                  max_historical_shift_atr, max_slope_change_atr)
            high_fit = stabilize(highs, (previous_fit.k_high, previous_fit.b_high))
            low_fit = stabilize(lows, (previous_fit.k_low, previous_fit.b_low))
        def zone(points, fit):
            return zone_half_width(zone_mode, atr, zone_atr_multiplier,
                                   residual_width(points, fit["slope"], fit["intercept"], residual_metric), residual_scale)
        upper, lower = zone(highs, high_fit), zone(lows, low_fit)
        geometry_ok = channel_geometry_valid(direction, high_fit, low_fit, start, i, atr, upper, lower,
                                             geometry_horizon_bars, min_channel_width_atr, max_channel_slope_ratio)
        upper_mid = high_fit["slope"] * i + high_fit["intercept"]
        lower_mid = low_fit["slope"] * i + low_fit["intercept"]
        close = float(ordered.close.iloc[i])
        width = upper_mid - lower_mid - upper - lower
        outside = max(lower_mid - lower - close, close - upper_mid - upper, 0)
        min_slope, max_slope = sorted((abs(high_fit["slope"]), abs(low_fit["slope"])))
        ratio = max_slope / min_slope if min_slope else None
        scale = atr if math.isfinite(atr) and atr > 0 else None
        errors = [fit["rmse"] / scale if scale else None for fit in (high_fit, low_fit)]
        record.update(geometry_valid=geometry_ok, r2_high=high_fit["r2"], r2_low=low_fit["r2"],
                      rmse_high_atr=errors[0], rmse_low_atr=errors[1], slope_ratio=ratio, width=width,
                      price_position=(close - lower_mid - lower) / width if width > 0 else None,
                      outside_distance_atr=outside / scale if scale else None, price_inside=outside == 0,
                      k_high=high_fit["slope"], b_high=high_fit["intercept"],
                      k_low=low_fit["slope"], b_low=low_fit["intercept"])
        if not geometry_ok:
            minimum_width = min_channel_width_atr * (scale or 0)
            if not directional_slopes_valid(direction, high_fit["slope"], low_fit["slope"], atr, i - start):
                reason = "INVALID_SLOPE_DIRECTION"
            elif ratio is None or min_slope <= 1e-12 or ratio > max_channel_slope_ratio:
                reason = "SLOPE_RATIO_EXCEEDED"
            else:
                reason = "ZONE_CROSSING_OR_WIDTH" if width <= minimum_width else "HISTORICAL_OR_PROJECTED_WIDTH"
            record.update(reason=reason, confirmation_reason=record["confirmation_reason"] or reason)
            return record, None
        score_parts = {
            "structure": record["structure_strength"],
            "fit": 1 / (1 + sum(errors) / 2) if scale else 0,
            "sample": min(1., min(len(highs), len(lows)) / (max(min_high_pivots, min_low_pivots) + 2)),
            "position": 1 / (1 + outside / (scale or max(width, 1e-12))),
            "shape": 1 / ratio,
        }
        record["score"] = sum(weights[key] * value for key, value in score_parts.items()) / sum(weights.values())
        return record, (highs, lows, high_fit, low_fit, baseline_high, baseline_low, upper, lower,
                        "CONFIRMED" if can_confirm else "FORMING")

    for i, timestamp in enumerate(times):
        breakout_row = None
        # A crossing is a property of the fit, not proof that the structure ended.
        if i < calculation_end and active is not None and active.crossing_index is not None and i >= active.crossing_index - 1e-12:
            close_active(i)
            runtime_state = "SEARCHING"
            # Keep channel_id, last valid coefficients, and confirmed pivots.
            active = None
        if i < calculation_end and (pending_snapshot is not None or (active is not None and active.state == "CONFIRMED")):
            reference = pending_snapshot or active
            bounds = geometry(reference, i)
            close = float(ordered.close.iloc[i])
            direction = "UP" if close > bounds["upper_outer"] else "DOWN" if close < bounds["lower_outer"] else None
            if pending_snapshot is not None and direction != pending_direction:
                reset_pending()
                runtime_state = active.state if active is not None else "SEARCHING"
                direction = None
                if active is not None:
                    active = replace(active, breakout_started_at_index=None, breakout_direction=None,
                                     breakout_atr=None, breakout_max_distance=0.0,
                                     breakout_consecutive_closes=0, breakout_snapshot=None)
                    versions[-1] = active
                    bounds = geometry(active, i)
                    direction = "UP" if close > bounds["upper_outer"] else "DOWN" if close < bounds["lower_outer"] else None
            if direction is not None:
                distance = close - bounds["upper_outer"] if direction == "UP" else bounds["lower_outer"] - close
                if pending_snapshot is None:
                    pending_snapshot = active
                    pending_started = i
                    pending_direction = direction
                    pending_count = 1
                    pending_max_distance = distance
                    atr_now = float(atr_values[i])
                    pending_atr = atr_now if np.isfinite(atr_now) and atr_now > 0 else None
                    snapshot = {"k_high": active.k_high, "b_high": active.b_high, "k_low": active.k_low,
                                "b_low": active.b_low, "upper_zone_half_width": active.upper_zone_half_width,
                                "lower_zone_half_width": active.lower_zone_half_width}
                else:
                    pending_count += 1
                    pending_max_distance = max(pending_max_distance, distance)
                    snapshot = {key: getattr(reference, key) for key in ("k_high", "b_high", "k_low", "b_low",
                                                                           "upper_zone_half_width", "lower_zone_half_width")}
                runtime_state = "BREAKOUT_PENDING"
                if active is not None:
                    active = replace(active, breakout_started_at_index=pending_started, breakout_direction=direction,
                                     breakout_atr=pending_atr, breakout_max_distance=pending_max_distance,
                                     breakout_consecutive_closes=pending_count, breakout_snapshot=snapshot)
                    versions[-1] = active
                if pending_count >= breakout_confirmation_bars and pending_atr is not None and distance > breakout_distance_atr * pending_atr:
                    breakout_sustained = True
                reached_limit = (max_breakout_pending_bars is not None
                                 and pending_count >= max_breakout_pending_bars and breakout_sustained)
                if breakout_log is not None:
                    breakout_row = {"index": i, "time": timestamp.isoformat(), "channel_id": reference.channel_id,
                                    "version_id": reference.version_id, "direction": direction,
                                    "duration_bars": i - pending_started + 1, "consecutive_closes": pending_count,
                                    "distance": distance, "distance_atr": distance / pending_atr if pending_atr else None,
                                    "max_distance": pending_max_distance, "conditions_met": breakout_sustained,
                                    "reason": "PENDING_LIMIT" if reached_limit else
                                    "WAITING_FOR_PIVOT_OR_REPLACEMENT" if breakout_sustained else "BREAKOUT_NOT_CONFIRMED"}
                    breakout_log.append(breakout_row)
                if reached_limit:
                    retire(i, "breakout_pending_limit")
        # Process all confirmations visible at this candle close.
        first_cursor = cursor
        while i < calculation_end and cursor < len(events) and int(events[cursor]["confirmed_index"]) <= i:
            confirmed.append(_pivot_record(events[cursor]))
            cursor += 1
        if cursor != first_cursor:
            previous_version = active or last_valid
            locked = previous_version is not None and previous_version.state == "CONFIRMED"
            found = []
            raw = {}
            for proposed_direction in ("UP", "DOWN"):
                rejected = [] if candidates_log is not None else None
                search = _structure_candidates(confirmed, proposed_direction, i, max_structure_violations,
                                               max_lookback_bars, retired_seeds[proposed_direction], rejected)
                raw[proposed_direction] = list(search) if parallel_candidates else list(filter(None, [next(search, None)]))
                if candidates_log is not None:
                    if not raw[proposed_direction] and not rejected:
                        candidates_log.append({"index": i, "time": timestamp.isoformat(), "direction": proposed_direction,
                                               "reason": "NO_STRUCTURE_START", "confirmation_reason": "NO_STRUCTURE_START"})
                    for proposed, violations, reason in rejected:
                        candidates_log.append({"index": i, "time": timestamp.isoformat(), "direction": proposed_direction,
                                               "structure_start_index": proposed[0]["index"], "violations": violations,
                                               "high_count": sum(p["kind"] == "HIGH" for p in proposed),
                                               "low_count": sum(p["kind"] == "LOW" for p in proposed),
                                               "reason": reason, "confirmation_reason": reason, "selected": False})
            locked_choice = None
            locked_violations = 0
            if locked:
                direction = previous_version.direction
                start = previous_version.structure_start_index
                seed = [p for p in confirmed if p["index"] >= start]
                opposite = {"LH", "LL"} if direction == "UP" else {"HH", "HL"}
                support = {"HH", "HL"} if direction == "UP" else {"LH", "LL"}
                locked_violations = violations = sum(p["classification"] in opposite for p in seed[3:])
                if violations <= max_structure_violations:
                    reference = (pending_snapshot if freeze_channel_during_breakout and pending_snapshot is not None
                                 else previous_version)
                    record, fit = evaluate_candidate(direction, seed, violations,
                                                     sum(p["classification"] in support for p in seed[1:]), i, reference)
                    if candidates_log is not None:
                        candidates_log.append(record)
                    if fit is not None:
                        locked_choice = (record, fit, reference)
                elif candidates_log is not None:
                    candidates_log.append({"index": i, "time": timestamp.isoformat(), "direction": direction,
                                           "structure_start_index": start, "violations": violations, "phase": "ADAPTATION",
                                           "reason": "LOCKED_STRUCTURE_VIOLATIONS"})
            if not locked or (breakout_sustained and (locked_choice is None or not locked_choice[0]["price_inside"])):
                for proposed_direction, possibilities in raw.items():
                    for proposed, violations, supporting in possibilities:
                        record, fit = evaluate_candidate(proposed_direction, proposed, violations, supporting, i)
                        if candidates_log is not None:
                            candidates_log.append(record)
                        if fit is None:
                            continue
                        if locked and (record["structure_start_index"] <= previous_version.structure_start_index
                                       or fit[-1] != "CONFIRMED" or not record["price_inside"]):
                            record["reason"] = "REPLACEMENT_NOT_READY"
                            continue
                        found.append((record, fit, None))
            elif candidates_log is not None:
                for proposed_direction, possibilities in raw.items():
                    for proposed, violations, _ in possibilities:
                        candidates_log.append({"index": i, "time": timestamp.isoformat(), "direction": proposed_direction,
                                               "structure_start_index": proposed[0]["index"], "violations": violations,
                                               "high_count": sum(p["kind"] == "HIGH" for p in proposed),
                                               "low_count": sum(p["kind"] == "LOW" for p in proposed),
                                               "reason": "ACTIVE_CONFIRMED_CHANNEL"})
            if found:
                if parallel_candidates:
                    best = max(found, key=lambda item: (item[1][-1] == "CONFIRMED", item[0]["score"],
                                                        item[0]["high_count"] + item[0]["low_count"],
                                                        -item[0]["structure_start_index"]))
                else:
                    best = max(found, key=lambda item: (previous_version is not None and item[0]["direction"] == previous_version.direction,
                                                        item[0]["high_count"] + item[0]["low_count"]))
            else:
                best = locked_choice
            for record, _, _ in found:
                if record is not best[0]:
                    record["reason"] = "LOWER_RANK"
                    if record["confirmation_reason"] is None:
                        record["confirmation_reason"] = "LOWER_RANK"
            if best is None:
                if locked and breakout_sustained and locked_violations > max_structure_violations:
                    retire(i, "confirmed_breakout_and_structure_destroyed")
                    if breakout_row is not None:
                        breakout_row["reason"] = "STRUCTURE_DESTROYED"
                elif not locked:
                    close_active(i)
                    runtime_state = "SEARCHING"
            else:
                record, fit, previous_fit = best
                record["selected"] = True
                direction, start_index, violations = (record[key] for key in ("direction", "structure_start_index", "violations"))
                highs, lows, high_fit, low_fit, baseline_high, baseline_low, upper_half, lower_half, state = fit
                if locked and previous_fit is None:
                    retire(i, "confirmed_breakout_and_new_channel")
                    if breakout_row is not None:
                        breakout_row["reason"] = "REPLACEMENT_CONFIRMED"
                elif previous_version is not None and (direction != previous_version.direction or
                        (parallel_candidates and start_index != previous_version.structure_start_index)):
                    close_active(i)
                    active_channel_id = None
                    last_valid = None
                else:
                    close_active(i)
                if active_channel_id is None:
                    channel_sequence += 1
                    active_channel_id = channel_sequence
                atr_now = float(atr_values[i])
                high_inside = sum(abs(p["price"] - (high_fit["slope"] * p["index"] + high_fit["intercept"])) <= upper_half for p in highs)
                low_inside = sum(abs(p["price"] - (low_fit["slope"] * p["index"] + low_fit["intercept"])) <= lower_half for p in lows)
                width_atr = (upper_half + lower_half) / atr_now if np.isfinite(atr_now) and atr_now > 0 else None
                version = ChannelVersion(len(versions) + 1, active_channel_id, i, timestamp.isoformat(), len(ordered), direction, state,
                                         start_index, times.iloc[start_index].isoformat(), violations, highs.copy(), lows.copy(),
                                         high_fit["weights"], low_fit["weights"],
                                         high_fit["slope"], high_fit["intercept"], high_fit["r2"], high_fit["weighted_r2"], high_fit["rmse"], len(highs),
                                         low_fit["slope"], low_fit["intercept"], low_fit["r2"], low_fit["weighted_r2"], low_fit["rmse"], len(lows),
                                         regression_mode if previous_fit is not None else "WLS", weight_decay, None, upper_half, lower_half, zone_mode,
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
                if pending_snapshot is not None:
                    active = replace(active, breakout_started_at_index=pending_started,
                                     breakout_direction=pending_direction, breakout_atr=pending_atr,
                                     breakout_max_distance=pending_max_distance,
                                     breakout_consecutive_closes=pending_count,
                                     breakout_snapshot={key: getattr(pending_snapshot, key) for key in
                                                        ("k_high", "b_high", "k_low", "b_low",
                                                         "upper_zone_half_width", "lower_zone_half_width")})
                versions.append(active)
                last_valid = active
                if pending_snapshot is not None and state == "CONFIRMED":
                    # The new confirmed fit may absorb the breakout; otherwise retain
                    # pending status and keep looking for a replacement structure.
                    bounds = geometry(active, i)
                    price = float(ordered.close.iloc[i])
                    if bounds["lower_outer"] <= price <= bounds["upper_outer"]:
                        if breakout_row is not None:
                            breakout_row["reason"] = "ADAPTATION_ABSORBED_BREAKOUT"
                        pending_snapshot = None
                        pending_started = None
                        pending_direction = None
                        pending_count = 0
                        breakout_sustained = False
                        active = replace(active, breakout_started_at_index=None, breakout_direction=None,
                                         breakout_atr=None, breakout_max_distance=0.0,
                                         breakout_consecutive_closes=0, breakout_snapshot=None)
                        versions[-1] = active
                if pending_snapshot is None:
                    runtime_state = state
        shown = active
        if shown is None:
            rows.append({"timestamp": timestamp, "index": i, "version_id": np.nan, "channel_id": np.nan, "direction": "", "state": "SEARCHING", "structure_start_index": np.nan,
                         "valid": False, "upper": np.nan, "lower": np.nan, "k_high": np.nan, "b_high": np.nan,
                         "r2_high": np.nan, "weighted_r2_high": np.nan, "rmse_high": np.nan, "high_pivots_count": np.nan,
                         "k_low": np.nan, "b_low": np.nan, "r2_low": np.nan, "weighted_r2_low": np.nan, "rmse_low": np.nan, "low_pivots_count": np.nan})
            continue
        upper = shown.k_high * i + shown.b_high
        lower = shown.k_low * i + shown.b_low
        bounds = geometry(shown, i)
        atr_now = float(atr_values[i])
        tolerance = breakout_atr_tolerance * atr_now if np.isfinite(atr_now) else 0.0
        event = interaction(ordered.iloc[i], bounds, touch_mode, tolerance)
        rows.append({"timestamp": timestamp, "index": i, "version_id": shown.version_id, "channel_id": shown.channel_id,
                     "direction": shown.direction, "state": runtime_state, "structure_start_index": shown.structure_start_index,
                     "valid": True, "upper": upper, "lower": lower,
                     "k_high": shown.k_high, "b_high": shown.b_high, "r2_high": shown.r2_high,
                     "weighted_r2_high": shown.weighted_r2_high, "rmse_high": shown.rmse_high, "high_pivots_count": shown.high_pivots_count,
                     "k_low": shown.k_low, "b_low": shown.b_low, "r2_low": shown.r2_low,
                     "weighted_r2_low": shown.weighted_r2_low, "rmse_low": shown.rmse_low, "low_pivots_count": shown.low_pivots_count,
                     "upper_inner": bounds["upper_inner"], "upper_outer": bounds["upper_outer"],
                     "lower_inner": bounds["lower_inner"], "lower_outer": bounds["lower_outer"],
                     "upper_zone_state": event["upper_state"], "lower_zone_state": event["lower_state"],
                     "upper_zone_touch": event["upper_touch"], "lower_zone_touch": event["lower_touch"],
                     "upper_zone_breakout": event["upper_breakout"], "lower_zone_breakout": event["lower_breakout"],
                     "breakout_started_at_index": shown.breakout_started_at_index,
                     "completed_at_index": shown.completed_at_index,
                     "breakout_direction": shown.breakout_direction,
                     "breakout_consecutive_closes": shown.breakout_consecutive_closes,
                     "breakout_max_distance": shown.breakout_max_distance})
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


def summarize_channels(versions: list[ChannelVersion], candle_count: int, history: pd.DataFrame | None = None) -> list[dict]:
    groups: dict[int, list[ChannelVersion]] = {}
    for version in versions:
        groups.setdefault(version.channel_id, []).append(version)
    rows = []
    for channel_id, group in groups.items():
        first, last = group[0], group[-1]
        lifecycle = history[history.channel_id == channel_id] if history is not None else pd.DataFrame()
        forming = int(lifecycle[lifecycle.state == "FORMING"].iloc[0]["index"]) if not lifecycle.empty and (lifecycle.state == "FORMING").any() else first.formed_index
        confirmed = int(lifecycle[lifecycle.state == "CONFIRMED"].iloc[0]["index"]) if not lifecycle.empty and (lifecycle.state == "CONFIRMED").any() else next((v.formed_index for v in group if v.state == "CONFIRMED"), None)
        first_confirmed = next((v for v in group if v.state == "CONFIRMED"), None)
        anchor = first_confirmed or first
        lifecycle_state = "COMPLETED" if last.completed_at_index is not None else str(lifecycle.iloc[-1].state) if not lifecycle.empty else last.state
        def time_at(index):
            if history is None or index is None or index < 0 or index >= len(history):
                return None
            return str(history.timestamp.iloc[index])
        rows.append({"channel_id": channel_id, "direction": first.direction, "state": lifecycle_state,
                     "structure_start_index": anchor.structure_start_index, "forming_at_index": forming,
                     "had_forming": any(v.state == "FORMING" for v in group),
                     "confirmed_at_index": confirmed, "invalidated_at_index": last.active_until_index if last.active_until_index < candle_count else None,
                     "breakout_started_at_index": last.breakout_started_at_index,
                     "breakout_started_at_time": time_at(last.breakout_started_at_index),
                     "completed_at_index": last.completed_at_index,
                     "completed_at_time": time_at(last.completed_at_index),
                     "breakout_direction": last.breakout_direction,
                     "breakout_reason": last.breakout_reason,
                     "breakout_max_distance": last.breakout_max_distance,
                     "breakout_consecutive_closes": last.breakout_consecutive_closes,
                     "breakout_snapshot": last.breakout_snapshot,
                     "regression_coefficients": {"k_high": last.k_high, "b_high": last.b_high, "k_low": last.k_low, "b_low": last.b_low},
                     "regression_zones": {"upper_zone_half_width": last.upper_zone_half_width, "lower_zone_half_width": last.lower_zone_half_width},
                     "duration_bars": last.active_until_index - first.formed_index,
                     "forming_delay_bars": forming - first.structure_start_index,
                     "confirmation_delay_bars": confirmed - anchor.structure_start_index if confirmed is not None else None,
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
