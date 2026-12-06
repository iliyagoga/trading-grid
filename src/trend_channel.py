"""Versioned regressions using only confirmed ZigZag pivots."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class ChannelVersion:
    version_id: int
    formed_index: int
    formed_at: str
    active_until_index: int  # exclusive
    high_pivots: list[dict]
    low_pivots: list[dict]
    k_high: float
    b_high: float
    r2_high: float
    k_low: float
    b_low: float
    r2_low: float

    def as_record(self) -> dict:
        return asdict(self)


HISTORY_COLUMNS = ["timestamp", "index", "version_id", "valid", "upper", "lower", "k_high", "b_high", "r2_high", "k_low", "b_low", "r2_low"]


def _fit(pivots: list[dict]) -> tuple[float, float, float]:
    x = np.array([p["index"] for p in pivots], dtype=float)
    y = np.array([p["price"] for p in pivots], dtype=float)
    k, b = np.polyfit(x, y, 1)
    predicted = k * x + b
    total = float(np.sum((y - y.mean()) ** 2))
    residual = float(np.sum((y - predicted) ** 2))
    r2 = 1 - residual / total if total > 1e-12 else (1.0 if residual < 1e-12 else 0.0)
    return float(k), float(b), float(r2)


def _pivot_record(pivot: dict) -> dict:
    return {"kind": str(pivot["kind"]), "index": int(pivot["index"]), "price": float(pivot["price"]),
            "pivot_time": str(pivot.get("pivot_time", "")), "confirmed_index": int(pivot["confirmed_index"]),
            "confirmed_at": str(pivot.get("confirmed_at", ""))}


def build_channel_state(candles: pd.DataFrame, pivots: pd.DataFrame, high_pivots_count: int = 3, low_pivots_count: int = 3) -> tuple[list[ChannelVersion], pd.DataFrame]:
    if high_pivots_count < 3 or low_pivots_count < 3:
        raise ValueError("each regression requires at least three confirmed pivots")
    ordered = candles.sort_values("timestamp").reset_index(drop=True)
    times = pd.to_datetime(ordered.timestamp, utc=True)
    events = pivots.sort_values("confirmed_index").to_dict("records")
    highs: list[dict] = []
    lows: list[dict] = []
    versions: list[ChannelVersion] = []
    rows = []
    cursor = 0
    active: ChannelVersion | None = None
    for i, timestamp in enumerate(times):
        while cursor < len(events) and int(events[cursor]["confirmed_index"]) <= i:
            pivot = _pivot_record(events[cursor])
            if pivot["kind"] == "HIGH":
                highs.append(pivot)
            elif pivot["kind"] == "LOW":
                lows.append(pivot)
            else:
                raise ValueError(f"unknown pivot kind: {pivot['kind']}")
            cursor += 1
            if len(highs) < high_pivots_count or len(lows) < low_pivots_count:
                continue
            if active is not None:
                active.active_until_index = i
            used_highs = highs[-high_pivots_count:].copy()
            used_lows = lows[-low_pivots_count:].copy()
            kh, bh, rh = _fit(used_highs)
            kl, bl, rl = _fit(used_lows)
            active = ChannelVersion(len(versions) + 1, i, timestamp.isoformat(), len(ordered),
                                    used_highs, used_lows, kh, bh, rh, kl, bl, rl)
            versions.append(active)
        if active is None:
            rows.append({"timestamp": timestamp, "index": i, "version_id": np.nan, "valid": False,
                         "upper": np.nan, "lower": np.nan, "k_high": np.nan, "b_high": np.nan,
                         "r2_high": np.nan, "k_low": np.nan, "b_low": np.nan, "r2_low": np.nan})
            continue
        upper = active.k_high * i + active.b_high
        lower = active.k_low * i + active.b_low
        valid = bool(upper >= lower)
        rows.append({"timestamp": timestamp, "index": i, "version_id": active.version_id, "valid": valid,
                     "upper": upper if valid else np.nan, "lower": lower if valid else np.nan,
                     "k_high": active.k_high, "b_high": active.b_high, "r2_high": active.r2_high,
                     "k_low": active.k_low, "b_low": active.b_low, "r2_low": active.r2_low})
    return versions, pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def build_channel(candles: pd.DataFrame, pivots: pd.DataFrame, high_pivots_count: int = 3, low_pivots_count: int = 3) -> pd.DataFrame:
    """Keep the per-candle history API for callers that only need values."""
    return build_channel_state(candles, pivots, high_pivots_count, low_pivots_count)[1]
