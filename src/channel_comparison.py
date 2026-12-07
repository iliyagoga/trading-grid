"""Chronological, out-of-sample comparison of channel parameters."""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .channel_evaluation import evaluate_forecast
from .trend_channel import _atr, build_channel_state
from .zigzag import calculate_zigzag


def compare_channels(candles: pd.DataFrame, cfg: dict, output_csv: str | Path | None = None,
                     deviations=(2, 3, 4, 5), depths=(5, 10, 15),
                     modes=("WLS", "STABLE_WLS"),
                     decays=(0.7, 0.8, 0.9, 0.95, 1.0),
                     violations=(0, 1, 2)) -> pd.DataFrame:
    """Score frozen confirmed versions at the configured horizon, never fitted to forecast bars."""
    frame = candles.sort_values("timestamp").reset_index(drop=True)
    zz, ch = cfg["zigzag"], cfg["channel"]
    horizon = ch["evaluation_horizon"]
    atr = _atr(frame, zz["atr_period"])
    rows = []
    for deviation, depth in product(deviations, depths):
        pivots = calculate_zigzag(frame, deviation, zz["min_bars_between_pivots"], "ATR", zz["atr_period"], depth)
        for mode, decay, allowed in product(modes, decays, violations):
            versions, _ = build_channel_state(frame, pivots, 3, 3,
                                              allowed, ch["equal_pivot_atr_tolerance"], ch["max_lookback_bars"], zz["atr_period"],
                                              decay, 2, 2, ch["zone_mode"], ch["zone_atr_multiplier"],
                                              ch["residual_metric"], ch["residual_scale"], ch["touch_mode"], ch["breakout_atr_tolerance"],
                                              mode, ch["stability_lambda"], ch["stability_anchor_count"],
                                              ch["stability_anchor_weight_start"], ch["stability_anchor_weight_end"],
                                              ch["enable_geometry_constraints"], ch["max_origin_shift_atr"],
                                              ch["max_historical_shift_atr"], ch["max_slope_change_atr"])
            samples = []
            for version in versions:
                if (version.state not in ("CONFIRMED", "COMPLETED") or version.high_pivots_count < 3 or version.low_pivots_count < 3
                        or version.formed_index + 1 + horizon > len(frame)):
                    continue
                metric = evaluate_forecast(frame, version, version.formed_index + 1, [horizon], zz["atr_period"],
                                           ch["touch_atr_tolerance"], ch["breakout_atr_tolerance"], atr, ch["touch_mode"]).iloc[0]
                if metric["complete"]:
                    samples.append(metric)
            sample = pd.DataFrame(samples)
            count = len(sample)
            coverage = float(sample.close_inside_pct.mean()) if count else None
            width = float(sample.mean_width_atr.mean()) if count else None
            outside = float(sample.mean_outside_deviation_atr.mean()) if count else None
            breakout = float(sample.bars_to_first_breakout.notna().mean()) if count else None
            # Narrow, accurate, durable channels score best. R² alone has no role.
            score = (coverage / 100 - 0.05 * width - 0.15 * outside - 0.15 * breakout) if count else None
            rows.append({"atr_deviation": deviation, "depth": depth, "regression_mode": mode, "weight_decay": decay,
                         "max_structure_violations": allowed, "forming_high": 2,
                         "forming_low": 2, "confirmed_high": 3,
                         "confirmed_low": 3, "horizon": horizon,
                         "confirmed_versions": sum(v.high_pivots_count >= 3 and v.low_pivots_count >= 3 for v in versions), "complete_forecasts": count,
                         "close_inside_pct": coverage, "mean_width_atr": width,
                         "mean_outside_deviation_atr": outside, "breakout_rate": breakout, "score": score})
    result = pd.DataFrame(rows).sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    if output_csv is not None:
        path = Path(output_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(path, index=False)
    return result
