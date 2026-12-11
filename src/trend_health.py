"""Streaming, read-only health assessment of confirmed channel versions."""
from collections import deque
from dataclasses import dataclass
from itertools import islice, takewhile
import math
from statistics import mean

from .regression_zones import geometry


HEALTH_STATES = ("HEALTHY", "WEAKENING", "CRITICAL")
HEALTH_INTS = {
    "health_structure_lookback": 6, "health_price_lookback": 48,
    "health_geometry_horizon": 24, "health_touch_lookback": 3,
    "health_bounce_evaluation_bars": 48,
}
HEALTH_RATIOS = {
    "health_min_structure_strength": .67, "health_min_inside_ratio": .7,
    "health_max_adverse_breakout_ratio": .1, "health_min_r2_high": .7,
    "health_min_r2_low": .7, "health_successful_bounce_fraction": .25,
    "health_healthy_threshold": .75, "health_weakening_threshold": .50,
}
HEALTH_WEIGHTS = {
    "structure_weight": .35, "price_behavior_weight": .30,
    "geometry_weight": .15, "bounce_weight": .20,
}
HEALTH_DEFAULTS = {
    "enable_trend_health_filter": True, "allowed_health_states": ["HEALTHY"],
    **HEALTH_INTS, **HEALTH_RATIOS, **HEALTH_WEIGHTS, "health_max_slope_ratio": 2.,
}
SCORE_FIELDS = ("structure_score", "price_behavior_score", "geometry_score", "bounce_score")


def _unit(value):
    return min(1., max(0., value))


def _minimum(value, threshold):
    return _unit(value / threshold) if threshold > 0 else 1.


def _maximum(value, threshold):
    return 1. if value <= threshold else threshold / value


def _width(bounds):
    return bounds["upper_inner"] - bounds["lower_inner"]


@dataclass
class Bounce:
    index: int
    version: object
    price: float
    spacing: int | None
    mfe: float = 0.
    mae: float = 0.
    depth: float = 0.


def _update_bounce(bounce, bar, index, sign, prefix, cfg):
    bounds = geometry(bounce.version, index)
    width = _width(bounds)
    if width <= 0 or index - bounce.index > cfg["health_bounce_evaluation_bars"]:
        return "UNRESOLVED"
    favorable, adverse = (bar.high, bar.low) if sign == 1 else (bar.low, bar.high)
    bounce.mfe = max(bounce.mfe, sign * (favorable - bounce.price))
    bounce.mae = max(bounce.mae, sign * (bounce.price - adverse))
    bounce.depth = max(bounce.depth, sign * (bar.close - bounds[f"{prefix}_inner"]) / width)
    if sign * (bar.close - bounds[f"{prefix}_outer"]) < 0:
        return "FAILED"
    if bounce.depth >= cfg["health_successful_bounce_fraction"]:
        return "SUCCESS"
    return None


def _structure(relevant, direction, cfg):
    positive = ("HH", "HL") if direction == "UP" else ("LH", "LL")
    negative = ("LH", "LL") if direction == "UP" else ("HH", "HL")
    strength = sum(p.classification in positive for p in relevant) / len(relevant) if relevant else None
    directional = (p for p in reversed(relevant) if p.classification not in ("EQH", "EQL"))
    violations = sum(1 for _ in takewhile(lambda p: p.classification in negative, directional))
    score = None if strength is None else _minimum(strength, cfg["health_min_structure_strength"]) * (
        1 - violations / cfg["health_structure_lookback"])
    return strength, violations, score


def _geometry_score(version, bounds, index, recent_change, cfg):
    slopes = sorted((abs(version.k_high), abs(version.k_low)))
    ratio = slopes[1] / slopes[0] if slopes[0] > 0 else None
    slope_score = _maximum(ratio, cfg["health_max_slope_ratio"]) if ratio is not None else 0.
    future_width = _width(geometry(version, index + cfg["health_geometry_horizon"]))
    width = _width(bounds)
    width_change = abs(future_width / width - 1)
    crossing = future_width <= 0
    fits = [(value, cfg[key]) for value, key in (
        (version.r2_high, "health_min_r2_high"), (version.r2_low, "health_min_r2_low"))
        if value is not None and math.isfinite(value)]
    parts = [_minimum(value, limit) for value, limit in fits]
    parts.extend((slope_score, 1 / (1 + width_change)))
    width_update, slope_update = recent_change
    if width_update is not None:
        parts.append(1 / (1 + width_update))
    if slope_update is not None:
        parts.append(1 / (1 + slope_update))
    return {
        "r2_high": version.r2_high, "r2_low": version.r2_low, "slope_ratio": ratio,
        "channel_width": width, "projected_width_change_ratio": width_change,
        "width_update_ratio": width_update, "slope_update_atr": slope_update,
        "zones_cross_in_horizon": crossing, "geometry_score": 0. if crossing else mean(parts),
    }


def assess_trend_health(frame, history, versions, classified, atr, cfg):
    """Use the pre-open version for each bar and consume pivots at their confirmation close.

    Scores: structure = strength/threshold capped at 1, penalized by violation streak.
    Price = mean of capped inside/minimum and maximum/adverse ratios.
    Geometry = mean of R²/minimum, maximum/slope ratio and 1/(1+relative
    change) terms, with zero for projected crossing. Bounce = success rate.
    Missing components and zero weights are omitted from the weighted average.
    """
    by_id = {v.version_id: v for v in versions}
    pivots = list(classified.sort_values("confirmed_index", kind="stable").itertuples(index=False)) if classified is not None else []
    confirmed, rows, outcomes = [], {}, []
    cursor = 0
    prices = deque(maxlen=cfg["health_price_lookback"])
    completed = deque(maxlen=cfg["health_touch_lookback"])
    changes = deque(maxlen=3)
    channel = last_version = pending = last_touch = None
    for i, bar in enumerate(frame.itertuples(index=False)):
        while cursor < len(pivots) and pivots[cursor].confirmed_index <= i:
            if pivots[cursor].classification:
                confirmed.append(pivots[cursor])
            cursor += 1
        if not i:
            continue
        row, prev = history.iloc[i], history.iloc[i - 1]
        pre = by_id.get(prev.version_id)
        if pre is None or pre.channel_id != row.channel_id or row.state == "COMPLETED":
            channel = None
            continue
        if channel != pre.channel_id:
            channel = pre.channel_id
            prices.clear()
            completed.clear()
            changes.clear()
            last_version = pending = last_touch = None
        if prev.state not in ("FORMING", "CONFIRMED", "BREAKOUT_PENDING"):
            pending = None
            continue
        bounds = geometry(pre, i)
        if _width(bounds) <= 0:
            continue
        sign, prefix = (1, "lower") if pre.direction == "UP" else (-1, "upper")
        inner, outer = bounds[f"{prefix}_inner"], bounds[f"{prefix}_outer"]
        adverse = sign * (bar.close - outer) < 0
        inside = bounds["lower_outer"] <= bar.close <= bounds["upper_outer"]
        old_bounds = geometry(pre, i - 1)
        old_close = float(frame.close.iloc[i - 1])
        approaches = (prev.state in ("FORMING", "CONFIRMED") and old_bounds["lower_inner"] <= old_close <= old_bounds["upper_inner"]
                      and sign * (old_close - old_bounds[f"{prefix}_inner"]) > 0
                      and sign * (bar.open - outer) >= 0)
        if pending is not None:
            result = _update_bounce(pending, bar, i, sign, prefix, cfg)
            if result:
                if result != "UNRESOLVED":
                    completed.append(result == "SUCCESS")
                    outcomes.append({"channel_id": channel, "version_id": pending.version.version_id,
                                     "touch_index": pending.index, "resolved_index": i, "result": result,
                                     "mfe": pending.mfe, "mae": pending.mae, "depth_fraction": pending.depth,
                                     "bars_since_previous_touch": pending.spacing})
                pending = None
        low, high = sorted((sign * bar.low, sign * bar.high))
        touched = pending is None and approaches and low <= sign * inner and high >= sign * outer
        if touched:
            spacing = i - last_touch if last_touch is not None else None
            last_touch = i
            pending = Bounce(i, pre, float(bar.low if sign == 1 else bar.high), spacing)
            if adverse:
                completed.append(False)
                outcomes.append({"channel_id": channel, "version_id": pre.version_id, "touch_index": i,
                                 "resolved_index": i, "result": "FAILED", "mfe": 0., "mae": 0.,
                                 "depth_fraction": 0., "bars_since_previous_touch": spacing})
                pending = None
        overshoot = max(bounds["lower_outer"] - bar.close, bar.close - bounds["upper_outer"], 0.)
        outside_atr = overshoot / atr[i] if atr[i] > 0 else None
        breach = adverse and (not prices or not prices[-1][1])
        prices.append((inside, adverse, touched, breach, outside_atr))
        if last_version is not None and pre.version_id != last_version.version_id:
            old_width = _width(geometry(last_version, i))
            width_change = abs(_width(bounds) / old_width - 1) if old_width > 0 else None
            slope_change = max(abs(pre.k_high - last_version.k_high), abs(pre.k_low - last_version.k_low))
            changes.append((width_change, slope_change * cfg["health_geometry_horizon"] / atr[i] if atr[i] > 0 else None))
        last_version = pre
        start = getattr(pre, "structure_start_index", 0)
        relevant = list(islice((p for p in reversed(confirmed) if p.index >= start),
                               cfg["health_structure_lookback"]))[::-1]
        strength, violations, structure = _structure(relevant, pre.direction, cfg)
        recent_change = tuple(mean(values) if values else None
                              for values in ([c[j] for c in changes if c[j] is not None] for j in (0, 1)))
        info = _geometry_score(pre, bounds, i, recent_change, cfg)
        inside_ratio = mean(p[0] for p in prices)
        adverse_ratio = mean(p[1] for p in prices)
        price_score = mean((_minimum(inside_ratio, cfg["health_min_inside_ratio"]),
                            _maximum(adverse_ratio, cfg["health_max_adverse_breakout_ratio"])))
        bounce_score = mean(completed) if len(completed) >= cfg["health_touch_lookback"] else None
        scores = (structure, price_score, info["geometry_score"], bounce_score)
        weighted = [(score, cfg[key]) for score, key in zip(scores, HEALTH_WEIGHTS)
                    if score is not None and cfg[key] > 0]
        total = sum(weight for _, weight in weighted)
        score = _unit(sum(value * weight for value, weight in weighted) / total) if total else None
        state = (None if score is None else "HEALTHY" if score >= cfg["health_healthy_threshold"]
                 else "WEAKENING" if score >= cfg["health_weakening_threshold"] else "CRITICAL")
        rows[i] = {**info, **dict(zip(SCORE_FIELDS, scores)), "index": i, "time": str(bar.timestamp),
                   "channel_id": channel, "version_id": pre.version_id, "direction": pre.direction,
                   "health_state": state, "health_score": score, "structure_strength": strength,
                   "structure_pivot_count": len(relevant), "consecutive_structure_violations": violations,
                   "inside_ratio": inside_ratio, "adverse_breakout_ratio": adverse_ratio,
                   "working_zone_touches": sum(p[2] for p in prices), "working_zone_breakouts": sum(p[3] for p in prices),
                   "max_outside_atr": max((p[4] for p in prices if p[4] is not None), default=None),
                   "successful_bounces": sum(completed), "failed_bounces": len(completed) - sum(completed)}
    return rows, outcomes
