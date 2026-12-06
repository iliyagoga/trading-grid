"""Streaming, confirmed ZigZag pivots. Decisions use candles through confirmation only."""
from __future__ import annotations

import math
import pandas as pd

PIVOT_COLUMNS = ["pivot_time", "confirmed_at", "kind", "price", "index", "confirmed_index"]


def calculate_zigzag(
    candles: pd.DataFrame,
    deviation: float,
    min_bars_between_pivots: int = 3,
    deviation_mode: str = "ATR",
    atr_period: int = 14,
    depth: int = 1,
) -> pd.DataFrame:
    if not math.isfinite(deviation) or deviation <= 0 or (deviation_mode == "percent" and deviation >= 100):
        raise ValueError("deviation must be positive (and below 100 in percent mode)")
    if deviation_mode not in ("percent", "ATR"):
        raise ValueError("deviation_mode must be percent or ATR")
    if min_bars_between_pivots < 1 or atr_period < 1 or depth < 1:
        raise ValueError("pivot spacing, atr_period and depth must be positive")
    needed = {"timestamp", "high", "low", "close"}
    if not needed.issubset(candles.columns):
        raise ValueError(f"candles must contain {sorted(needed)}")
    frame = candles.sort_values("timestamp").reset_index(drop=True)
    if frame.empty:
        return pd.DataFrame(columns=PIVOT_COLUMNS)
    times = pd.to_datetime(frame.timestamp, utc=True)
    prices = pd.to_numeric(frame.close, errors="raise").to_numpy(dtype=float)
    bar_highs = pd.to_numeric(frame.high, errors="raise").to_numpy(dtype=float)
    bar_lows = pd.to_numeric(frame.low, errors="raise").to_numpy(dtype=float)
    if not all(math.isfinite(x) and x > 0 for series in (prices, bar_highs, bar_lows) for x in series):
        raise ValueError("OHLC prices must be finite and positive")
    atr = None
    if deviation_mode == "ATR":
        highs = pd.to_numeric(frame.high, errors="raise")
        lows = pd.to_numeric(frame.low, errors="raise")
        previous = pd.Series(prices).shift(1)
        tr = pd.concat([highs - lows, (highs - previous).abs(), (lows - previous).abs()], axis=1).max(axis=1)
        atr = tr.rolling(atr_period, min_periods=atr_period).mean().to_numpy()
    pivots: list[dict] = []
    high, low = float(bar_highs[0]), float(bar_lows[0])
    high_i = low_i = 0
    direction = 0

    def enough(pivot_price: float, current: float, i: int, from_high: bool) -> bool:
        if deviation_mode == "ATR":
            return math.isfinite(atr[i]) and abs(current - pivot_price) >= deviation * atr[i] - 1e-10
        change = (pivot_price - current) / pivot_price if from_high else (current - pivot_price) / pivot_price
        return change >= deviation / 100 - 1e-12

    def add(kind: str, j: int, i: int) -> None:
        pivots.append({"pivot_time": times.iloc[j], "confirmed_at": times.iloc[i], "kind": kind,
                       "price": float(bar_highs[j] if kind == "HIGH" else bar_lows[j]), "index": j, "confirmed_index": i})

    for i in range(1, len(prices)):
        price = float(prices[i])
        if direction == 0:
            if bar_highs[i] > high:
                high, high_i = bar_highs[i], i
            if bar_lows[i] < low:
                low, low_i = bar_lows[i], i
            if low_i < high_i and i - low_i >= depth and enough(low, price, i, False):
                add("LOW", low_i, i)
                direction = 1
            elif high_i < low_i and i - high_i >= depth and enough(high, price, i, True):
                add("HIGH", high_i, i)
                direction = -1
        elif direction == 1:
            if bar_highs[i] >= high:
                high, high_i = bar_highs[i], i
            elif i - high_i >= depth and high_i - pivots[-1]["index"] >= min_bars_between_pivots and enough(high, price, i, True):
                add("HIGH", high_i, i)
                direction = -1
                low, low_i = bar_lows[i], i
        else:
            if bar_lows[i] <= low:
                low, low_i = bar_lows[i], i
            elif i - low_i >= depth and low_i - pivots[-1]["index"] >= min_bars_between_pivots and enough(low, price, i, False):
                add("LOW", low_i, i)
                direction = 1
                high, high_i = bar_highs[i], i
    return pd.DataFrame(pivots, columns=PIVOT_COLUMNS)
