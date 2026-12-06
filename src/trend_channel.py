"""Adaptive market-structure channels built from confirmed ZigZag pivots."""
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
    direction: str
    structure_start_index: int
    structure_start_time: str
    structure_violations: int
    high_pivots: list[dict]
    low_pivots: list[dict]
    k_high: float
    b_high: float
    r2_high: float
    rmse_high: float
    high_pivots_count: int
    k_low: float
    b_low: float
    r2_low: float
    rmse_low: float
    low_pivots_count: int

    def as_record(self) -> dict:
        record = asdict(self)
        record.update(slope_high=self.k_high, intercept_high=self.b_high,
                      slope_low=self.k_low, intercept_low=self.b_low)
        return record


HISTORY_COLUMNS = ["timestamp", "index", "version_id", "direction", "structure_start_index", "valid", "upper", "lower", "k_high", "b_high", "r2_high", "rmse_high", "high_pivots_count", "k_low", "b_low", "r2_low", "rmse_low", "low_pivots_count"]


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


def _fit(pivots: list[dict]) -> tuple[float, float, float, float]:
    x = np.array([p["index"] for p in pivots], dtype=float)
    y = np.array([p["price"] for p in pivots], dtype=float)
    k, b = np.polyfit(x, y, 1)
    predicted = k * x + b
    residual = float(np.sum((y - predicted) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - residual / total if total > 1e-12 else (1.0 if residual < 1e-12 else 0.0)
    return float(k), float(b), float(r2), float(np.sqrt(residual / len(x)))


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


def build_channel_state(candles: pd.DataFrame, pivots: pd.DataFrame, min_high_pivots: int = 3, min_low_pivots: int = 3,
                        max_structure_violations: int = 1, equal_pivot_atr_tolerance: float = 0.2,
                        max_lookback_bars: int | None = None, atr_period: int = 14) -> tuple[list[ChannelVersion], pd.DataFrame]:
    if min_high_pivots < 3 or min_low_pivots < 3 or max_structure_violations < 0 or (max_lookback_bars is not None and max_lookback_bars < 1):
        raise ValueError("invalid structure channel settings")
    ordered = candles.sort_values("timestamp").reset_index(drop=True)
    times = pd.to_datetime(ordered.timestamp, utc=True)
    events = classify_pivots(ordered, pivots, atr_period, equal_pivot_atr_tolerance).to_dict("records")
    confirmed: list[dict] = []
    versions: list[ChannelVersion] = []
    rows = []
    cursor = 0
    active: ChannelVersion | None = None
    previous_direction: str | None = None
    for i, timestamp in enumerate(times):
        while cursor < len(events) and int(events[cursor]["confirmed_index"]) <= i:
            confirmed.append(_pivot_record(events[cursor]))
            cursor += 1
            candidates = {direction: _structure_suffix(confirmed, direction, i, max_structure_violations, max_lookback_bars)
                          for direction in ("UP", "DOWN")}
            if previous_direction is not None and candidates[previous_direction] is not None:
                direction = previous_direction
            else:
                viable = [(direction, candidate) for direction, candidate in candidates.items() if candidate is not None]
                direction = max(viable, key=lambda item: (len(item[1][0]), item[1][2]))[0] if viable else None
            if active is not None:
                active.active_until_index = i
                active = None
            if direction is None:
                previous_direction = None
                continue
            selected, violations, _ = candidates[direction]
            highs = [p for p in selected if p["kind"] == "HIGH"]
            lows = [p for p in selected if p["kind"] == "LOW"]
            previous_direction = direction
            if len(highs) < min_high_pivots or len(lows) < min_low_pivots:
                continue
            start_index = min(p["index"] for p in selected)
            kh, bh, rh, mh = _fit(highs)
            kl, bl, rl, ml = _fit(lows)
            active = ChannelVersion(len(versions) + 1, i, timestamp.isoformat(), len(ordered), direction,
                                    start_index, times.iloc[start_index].isoformat(), violations, highs.copy(), lows.copy(),
                                    kh, bh, rh, mh, len(highs), kl, bl, rl, ml, len(lows))
            versions.append(active)
        if active is None:
            rows.append({"timestamp": timestamp, "index": i, "version_id": np.nan, "direction": "", "structure_start_index": np.nan,
                         "valid": False, "upper": np.nan, "lower": np.nan, "k_high": np.nan, "b_high": np.nan,
                         "r2_high": np.nan, "rmse_high": np.nan, "high_pivots_count": np.nan,
                         "k_low": np.nan, "b_low": np.nan, "r2_low": np.nan, "rmse_low": np.nan, "low_pivots_count": np.nan})
            continue
        upper = active.k_high * i + active.b_high
        lower = active.k_low * i + active.b_low
        valid = bool(upper >= lower)
        rows.append({"timestamp": timestamp, "index": i, "version_id": active.version_id, "direction": active.direction,
                     "structure_start_index": active.structure_start_index, "valid": valid,
                     "upper": upper if valid else np.nan, "lower": lower if valid else np.nan,
                     "k_high": active.k_high, "b_high": active.b_high, "r2_high": active.r2_high,
                     "rmse_high": active.rmse_high, "high_pivots_count": active.high_pivots_count,
                     "k_low": active.k_low, "b_low": active.b_low, "r2_low": active.r2_low,
                     "rmse_low": active.rmse_low, "low_pivots_count": active.low_pivots_count})
    return versions, pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def build_channel(candles: pd.DataFrame, pivots: pd.DataFrame, min_high_pivots: int = 3, min_low_pivots: int = 3,
                  max_structure_violations: int = 1, equal_pivot_atr_tolerance: float = 0.2,
                  max_lookback_bars: int | None = None, atr_period: int = 14) -> pd.DataFrame:
    return build_channel_state(candles, pivots, min_high_pivots, min_low_pivots, max_structure_violations,
                               equal_pivot_atr_tolerance, max_lookback_bars, atr_period)[1]
