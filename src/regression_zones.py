"""Frozen regression-zone geometry and candle interaction primitives."""
from __future__ import annotations

import math
import numpy as np


ZONE_MODES = ("ATR", "RESIDUAL", "HYBRID")
RESIDUAL_METRICS = ("MAE", "MEDIAN_ABS", "RMSE")
TOUCH_MODES = ("wick_touch", "close_touch")


def residual_width(pivots: list[dict], slope: float, intercept: float, metric: str) -> float:
    residuals = np.array([abs(float(p["price"]) - (slope * int(p["index"]) + intercept)) for p in pivots])
    if metric == "MAE":
        return float(np.mean(residuals))
    if metric == "MEDIAN_ABS":
        return float(np.median(residuals))
    if metric == "RMSE":
        return float(np.sqrt(np.mean(residuals ** 2)))
    raise ValueError("invalid residual metric")


def zone_half_width(mode: str, atr: float, atr_multiplier: float, residual: float, residual_scale: float) -> float:
    if mode not in ZONE_MODES or atr_multiplier < 0 or residual_scale < 0 or residual < 0:
        raise ValueError("invalid zone settings")
    atr_component = atr * atr_multiplier if math.isfinite(atr) and atr > 0 else 0.0
    residual_component = residual * residual_scale
    return {"ATR": atr_component, "RESIDUAL": residual_component,
            "HYBRID": max(atr_component, residual_component)}[mode]


def geometry(version, index: float) -> dict[str, float]:
    upper_mid = version.k_high * index + version.b_high
    lower_mid = version.k_low * index + version.b_low
    uh, lh = version.upper_zone_half_width, version.lower_zone_half_width
    return {"upper_mid": upper_mid, "upper_inner": upper_mid - uh, "upper_outer": upper_mid + uh,
            "lower_mid": lower_mid, "lower_inner": lower_mid + lh, "lower_outer": lower_mid - lh}


def interaction(bar, bounds: dict[str, float], touch_mode: str = "wick_touch", breakout_tolerance: float = 0.0) -> dict:
    if touch_mode not in TOUCH_MODES or breakout_tolerance < 0:
        raise ValueError("invalid interaction settings")
    close, high, low = float(bar.close), float(bar.high), float(bar.low)
    upper_touch = (bounds["upper_inner"] <= close <= bounds["upper_outer"] if touch_mode == "close_touch" else
                   high >= bounds["upper_inner"] and low <= bounds["upper_outer"])
    lower_touch = (bounds["lower_outer"] <= close <= bounds["lower_inner"] if touch_mode == "close_touch" else
                   high >= bounds["lower_outer"] and low <= bounds["lower_inner"])
    upper_breakout = close > bounds["upper_outer"] + breakout_tolerance
    lower_breakout = close < bounds["lower_outer"] - breakout_tolerance
    return {"upper_state": "ABOVE_UPPER_ZONE" if close > bounds["upper_outer"] else "INSIDE_UPPER_ZONE" if upper_touch else "BELOW_UPPER_ZONE",
            "lower_state": "BELOW_LOWER_ZONE" if close < bounds["lower_outer"] else "INSIDE_LOWER_ZONE" if lower_touch else "ABOVE_LOWER_ZONE",
            "upper_touch": upper_touch, "lower_touch": lower_touch,
            "upper_breakout": upper_breakout, "lower_breakout": lower_breakout,
            "inside_core": bounds["lower_inner"] <= close <= bounds["upper_inner"],
            "upper_penetration": max(0.0, min(close if touch_mode == "close_touch" else high, bounds["upper_outer"]) - bounds["upper_inner"]) if upper_touch else 0.0,
            "lower_penetration": max(0.0, bounds["lower_inner"] - max(close if touch_mode == "close_touch" else low, bounds["lower_outer"])) if lower_touch else 0.0,
            "upper_breakout_depth": max(0.0, close - bounds["upper_outer"]),
            "lower_breakout_depth": max(0.0, bounds["lower_outer"] - close)}
