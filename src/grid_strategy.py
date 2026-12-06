from __future__ import annotations

import numpy as np
import pandas as pd
from .models import Order


def build_grid(candles: pd.DataFrame, lookback: int, count: int, extension_pct: float = 0.0) -> tuple[float, float, float, list[float]]:
    if len(candles) < lookback:
        raise ValueError(f"Need {lookback} closed candles, received {len(candles)}")
    window = candles.iloc[-lookback:]
    lower, upper = float(window["low"].min()), float(window["high"].max())
    if upper <= lower:
        raise ValueError("Grid range must have positive width")
    width = upper - lower
    extension = width * extension_pct / 100
    lower -= extension
    upper += extension
    step = (upper - lower) / count
    return lower, upper, step, [lower + step * i for i in range(count + 1)]


def entry_orders(levels: list[float], price: float, qty: float, timestamp: pd.Timestamp) -> list[Order]:
    orders = []
    for i, level in enumerate(levels):
        if level < price:
            orders.append(Order(i, "long", level, qty, timestamp))
        elif level > price:
            orders.append(Order(i, "short", level, qty, timestamp))
    return orders


def profitable_step(step: float, price: float, qty_base: float, maker_fee: float, slippage_pct: float) -> bool:
    gross = step * qty_base
    estimated_cost = price * qty_base * (2 * maker_fee + slippage_pct / 100)
    return gross > estimated_cost
