"""Independent rolling regressions through confirmed ZigZag highs and lows."""
from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY_COLUMNS = ["timestamp", "index", "valid", "upper", "lower", "k_high", "b_high", "r2_high", "k_low", "b_low", "r2_low", "high_confirmed_index", "low_confirmed_index"]


def _fit(pivots: list[dict], count: int) -> tuple[float, float, float]:
    recent = pivots[-count:]
    x = np.array([p["index"] for p in recent], dtype=float)
    y = np.array([p["price"] for p in recent], dtype=float)
    k, b = np.polyfit(x, y, 1)
    predicted = k * x + b
    total = float(np.sum((y - y.mean()) ** 2))
    residual = float(np.sum((y - predicted) ** 2))
    r2 = 1 - residual / total if total > 1e-12 else (1.0 if residual < 1e-12 else 0.0)
    return float(k), float(b), float(r2)


def build_channel(candles: pd.DataFrame, pivots: pd.DataFrame, high_pivots_count: int = 3, low_pivots_count: int = 3) -> pd.DataFrame:
    if high_pivots_count < 2 or low_pivots_count < 2:
        raise ValueError("each regression requires at least two pivots")
    ordered = candles.sort_values("timestamp").reset_index(drop=True)
    events = pivots.sort_values("confirmed_index").to_dict("records")
    highs: list[dict] = []
    lows: list[dict] = []
    high_fit = low_fit = None
    high_confirmed = low_confirmed = None
    rows = []
    cursor = 0
    for i, timestamp in enumerate(pd.to_datetime(ordered.timestamp, utc=True)):
        while cursor < len(events) and events[cursor]["confirmed_index"] <= i:
            pivot = events[cursor]
            if pivot["kind"] == "HIGH":
                highs.append(pivot)
                high_confirmed = int(pivot["confirmed_index"])
                if len(highs) >= high_pivots_count:
                    high_fit = _fit(highs, high_pivots_count)
            else:
                lows.append(pivot)
                low_confirmed = int(pivot["confirmed_index"])
                if len(lows) >= low_pivots_count:
                    low_fit = _fit(lows, low_pivots_count)
            cursor += 1
        upper = high_fit[0] * i + high_fit[1] if high_fit else np.nan
        lower = low_fit[0] * i + low_fit[1] if low_fit else np.nan
        valid = bool(high_fit and low_fit and upper >= lower)
        rows.append({"timestamp": timestamp, "index": i, "valid": valid,
                     "upper": upper if valid else np.nan, "lower": lower if valid else np.nan,
                     "k_high": high_fit[0] if high_fit else np.nan, "b_high": high_fit[1] if high_fit else np.nan,
                     "r2_high": high_fit[2] if high_fit else np.nan,
                     "k_low": low_fit[0] if low_fit else np.nan, "b_low": low_fit[1] if low_fit else np.nan,
                     "r2_low": low_fit[2] if low_fit else np.nan,
                     "high_confirmed_index": high_confirmed if high_confirmed is not None else np.nan,
                     "low_confirmed_index": low_confirmed if low_confirmed is not None else np.nan})
    return pd.DataFrame(rows, columns=HISTORY_COLUMNS)
