"""Out-of-sample evaluation of a frozen channel projection."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .trend_channel import ChannelVersion, _atr
from .regression_zones import geometry, interaction

DEFAULT_HORIZONS = (12, 24, 48, 72, 168)


def evaluate_forecast(candles: pd.DataFrame, version: ChannelVersion | None, cutoff: int,
                      horizons: list[int] | tuple[int, ...] = DEFAULT_HORIZONS, atr_period: int = 14,
                      touch_atr_tolerance: float = 0.25, breakout_atr_tolerance: float = 0.5,
                      atr_values: np.ndarray | None = None, touch_mode: str = "wick_touch") -> pd.DataFrame:
    if cutoff < 0 or any(h < 1 for h in horizons) or touch_atr_tolerance < 0 or breakout_atr_tolerance < 0:
        raise ValueError("invalid forecast evaluation settings")
    frame = candles.sort_values("timestamp").reset_index(drop=True)
    if atr_values is None:
        atr_values = _atr(frame, atr_period)
    rows = []
    for horizon in horizons:
        available_end = min(len(frame), cutoff + horizon)
        crossing_end = math.ceil(version.crossing_index) if version is not None and version.crossing_index is not None else len(frame)
        end = min(available_end, crossing_end)
        indices = range(cutoff, max(cutoff, end))
        inside_close = inside_full = above = below = 0
        outside_price = []
        outside_atr = []
        widths_atr = []
        upper_touch_events = lower_touch_events = 0
        touching_upper = touching_lower = False
        first_breakout = None
        zone_upper = zone_lower = zone_core = zone_upper_breakouts = zone_lower_breakouts = 0
        zone_upper_events = zone_lower_events = 0
        previous_upper_touch = previous_lower_touch = False
        first_upper_touch = first_lower_touch = first_zone_breakout = None
        zone_depths, zone_breakout_depths = [], []
        for i in indices if version is not None else ():
            bar = frame.iloc[i]
            upper = version.k_high * i + version.b_high
            lower = version.k_low * i + version.b_low
            atr = float(atr_values[i])
            if not np.isfinite(atr) or atr <= 0:
                atr = float("nan")
            inside_close += lower <= bar.close <= upper
            inside_full += lower <= bar.low and bar.high <= upper
            above += bar.close > upper
            below += bar.close < lower
            distance = max(float(bar.close - upper), float(lower - bar.close), 0.0)
            if distance > 0:
                outside_price.append(distance)
                if np.isfinite(atr):
                    outside_atr.append(distance / atr)
            if np.isfinite(atr):
                widths_atr.append((upper - lower) / atr)
                zone = touch_atr_tolerance * atr
                upper_touch = bar.high >= upper - zone and bar.low <= upper + zone
                lower_touch = bar.high >= lower - zone and bar.low <= lower + zone
                if first_breakout is None and (bar.close > upper + breakout_atr_tolerance * atr or bar.close < lower - breakout_atr_tolerance * atr):
                    first_breakout = i
            else:
                upper_touch = lower_touch = False
            if upper_touch and not touching_upper:
                upper_touch_events += 1
            if lower_touch and not touching_lower:
                lower_touch_events += 1
            touching_upper, touching_lower = upper_touch, lower_touch
            bounds = geometry(version, i)
            zone_event = interaction(bar, bounds, touch_mode, breakout_atr_tolerance * atr if np.isfinite(atr) else 0.0)
            zone_upper += zone_event["upper_touch"]
            zone_lower += zone_event["lower_touch"]
            zone_core += zone_event["inside_core"]
            zone_upper_breakouts += zone_event["upper_breakout"]
            zone_lower_breakouts += zone_event["lower_breakout"]
            if zone_event["upper_touch"] and not previous_upper_touch:
                zone_upper_events += 1
            if zone_event["lower_touch"] and not previous_lower_touch:
                zone_lower_events += 1
            previous_upper_touch, previous_lower_touch = zone_event["upper_touch"], zone_event["lower_touch"]
            if first_upper_touch is None and zone_event["upper_touch"]:
                first_upper_touch = i
            if first_lower_touch is None and zone_event["lower_touch"]:
                first_lower_touch = i
            if first_zone_breakout is None and (zone_event["upper_breakout"] or zone_event["lower_breakout"]):
                first_zone_breakout = i
            penetration = zone_event["upper_penetration"] + zone_event["lower_penetration"]
            breakout_depth = zone_event["upper_breakout_depth"] + zone_event["lower_breakout_depth"]
            if penetration:
                zone_depths.append(penetration / atr if np.isfinite(atr) else penetration)
            if breakout_depth:
                zone_breakout_depths.append(breakout_depth / atr if np.isfinite(atr) else breakout_depth)
        count = len(indices) if version is not None else 0
        rows.append({"horizon": horizon, "evaluated_candles": count, "complete": count == horizon,
                     "status": "no_channel" if version is None else ("complete" if count == horizon else "incomplete"),
                     "close_inside_pct": 100 * inside_close / count if count else None,
                     "full_candle_inside_pct": 100 * inside_full / count if count else None,
                     "close_above_pct": 100 * above / count if count else None,
                     "close_below_pct": 100 * below / count if count else None,
                     "mean_outside_deviation_atr": float(np.mean(outside_atr)) if outside_atr else 0.0 if count else None,
                     "max_outside_deviation_price": max(outside_price, default=0.0) if count else None,
                     "max_outside_deviation_atr": max(outside_atr, default=0.0) if count else None,
                     "upper_touch_events": upper_touch_events, "lower_touch_events": lower_touch_events,
                     "bars_to_first_breakout": first_breakout - cutoff + 1 if first_breakout is not None else None,
                     "first_breakout_at": str(frame.timestamp.iloc[first_breakout]) if first_breakout is not None else None,
                     "mean_width_atr": float(np.mean(widths_atr)) if widths_atr else None,
                     "forecast_crossing_index": version.crossing_index if version is not None else None,
                     "upper_zone_touch_pct": 100 * zone_upper / count if count else None,
                     "lower_zone_touch_pct": 100 * zone_lower / count if count else None,
                     "inner_channel_close_pct": 100 * zone_core / count if count else None,
                     "upper_zone_breakout_pct": 100 * zone_upper_breakouts / count if count else None,
                     "lower_zone_breakout_pct": 100 * zone_lower_breakouts / count if count else None,
                     "mean_zone_penetration_atr": float(np.mean(zone_depths)) if zone_depths else 0.0 if count else None,
                     "mean_zone_breakout_depth_atr": float(np.mean(zone_breakout_depths)) if zone_breakout_depths else 0.0 if count else None,
                     "upper_zone_touch_events": zone_upper_events, "lower_zone_touch_events": zone_lower_events,
                     "bars_to_first_upper_zone_touch": first_upper_touch - cutoff + 1 if first_upper_touch is not None else None,
                     "bars_to_first_lower_zone_touch": first_lower_touch - cutoff + 1 if first_lower_touch is not None else None,
                     "bars_to_first_zone_breakout": first_zone_breakout - cutoff + 1 if first_zone_breakout is not None else None,
                     "upper_zone_width_atr": 2 * version.upper_zone_half_width / float(atr_values[cutoff - 1]) if version is not None and cutoff > 0 and np.isfinite(atr_values[cutoff - 1]) and atr_values[cutoff - 1] > 0 else None,
                     "lower_zone_width_atr": 2 * version.lower_zone_half_width / float(atr_values[cutoff - 1]) if version is not None and cutoff > 0 and np.isfinite(atr_values[cutoff - 1]) and atr_values[cutoff - 1] > 0 else None})
    return pd.DataFrame(rows)
