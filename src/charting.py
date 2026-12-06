"""Separate historical chart and ZigZag workflow."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import yaml

from .market_data import load_or_fetch, report_gaps
from .zigzag import calculate_zigzag
from .trend_channel import build_channel

TIMEFRAMES = ("1m", "5m", "15m", "1H", "4H", "1D")


def load_chart_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return validate_chart_config(cfg)


def validate_chart_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict) or not isinstance(cfg.get("data"), dict):
        raise ValueError("Chart YAML requires a data mapping")
    data = cfg["data"]
    for field in ("instrument", "timeframe", "start_date", "end_date"):
        if not data.get(field):
            raise ValueError(f"Missing data.{field}")
    if not re.fullmatch(r"[A-Z0-9-]+-USDT-SWAP", str(data["instrument"])):
        raise ValueError("instrument must be an OKX USDT-SWAP ID")
    if data["timeframe"] not in TIMEFRAMES:
        raise ValueError(f"timeframe must be one of {TIMEFRAMES}")
    start = pd.Timestamp(data["start_date"], tz="UTC")
    end = pd.Timestamp(data["end_date"], tz="UTC")
    if start >= end:
        raise ValueError("end_date must be later than start_date")
    zigzag = cfg.setdefault("zigzag", {})
    zigzag.setdefault("deviation_mode", "ATR")
    if zigzag["deviation_mode"] not in ("ATR", "percent"):
        raise ValueError("zigzag.deviation_mode must be ATR or percent")
    try:
        zigzag["deviation"] = float(zigzag.get("deviation", 2.0))
        if not math.isfinite(zigzag["deviation"]) or zigzag["deviation"] <= 0 or (zigzag["deviation_mode"] == "percent" and zigzag["deviation"] >= 100):
            raise ValueError("invalid deviation")
        for section, key, default, minimum in (("zigzag", "atr_period", 14, 1), ("zigzag", "min_bars_between_pivots", 3, 1), ("zigzag", "depth", 1, 1), ("channel", "high_pivots_count", 3, 2), ("channel", "low_pivots_count", 3, 2)):
            target = cfg.setdefault(section, {})
            raw = target.get(key, default)
            if isinstance(raw, bool) or str(raw) != str(int(raw)) or int(raw) < minimum:
                raise ValueError(key)
            target[key] = int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid ZigZag/channel parameter: {exc}") from exc
    data.setdefault("cache_dir", "data")
    data.setdefault("results_dir", "results")
    return cfg


def download_chart_data(cfg: dict) -> tuple[pd.DataFrame, Path]:
    data = cfg["data"]
    frame = load_or_fetch(data["instrument"], data["timeframe"], data["start_date"], data["end_date"], data["cache_dir"])
    if frame.empty:
        raise ValueError("OKX returned no completed candles for this range")
    csv_path = Path(data["cache_dir"]) / f"{data['instrument']}_{data['timeframe']}_{data['start_date']}_{data['end_date']}.csv"
    return frame, csv_path


def create_chart(cfg: dict, candles: pd.DataFrame | None = None) -> dict:
    data = cfg["data"]
    if candles is None:
        candles, csv_path = download_chart_data(cfg)
    else:
        csv_path = Path(data["cache_dir"]) / f"{data['instrument']}_{data['timeframe']}_{data['start_date']}_{data['end_date']}.csv"
    zz = cfg["zigzag"]
    ch = cfg["channel"]
    pivots = calculate_zigzag(candles, zz["deviation"], zz["min_bars_between_pivots"], zz["deviation_mode"], zz["atr_period"], zz["depth"])
    history = build_channel(candles, pivots, ch["high_pivots_count"], ch["low_pivots_count"])
    label = f"{data['instrument']}_{data['timeframe']}_{data['start_date']}_{data['end_date']}_{zz['deviation_mode']}_{zz['deviation']:g}_atr{zz['atr_period']}_spacing{zz['min_bars_between_pivots']}_depth{zz['depth']}_h{ch['high_pivots_count']}_l{ch['low_pivots_count']}"
    out = Path(data["results_dir"]) / "charts" / label
    out.mkdir(parents=True, exist_ok=True)
    pivot_path = out / "pivots.csv"
    pivots.to_csv(pivot_path, index=False)
    history_path = out / "channel_history.csv"
    history.to_csv(history_path, index=False)
    frame = candles.sort_values("timestamp").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(16, 7))
    for i, bar in frame.iterrows():
        color = "#168a70" if bar.close >= bar.open else "#cf5959"
        ax.vlines(i, bar.low, bar.high, color=color, linewidth=0.7)
        ax.add_patch(Rectangle((i - 0.3, min(bar.open, bar.close)), 0.6, max(abs(bar.close - bar.open), 0.01), facecolor=color, edgecolor=color, linewidth=0.4))
    if not pivots.empty:
        ax.plot(pivots.confirmed_index, pivots.price, color="#d79c18", linewidth=1.5, label="ZigZag (at confirmation)")
        for kind, color, marker in (("HIGH", "#aa3030", "v"), ("LOW", "#0b7259", "^")):
            points = pivots[pivots.kind == kind]
            ax.scatter(points["index"], points.price, c=color, marker=marker, s=35, label=f"Confirmed {kind}", zorder=3)
    valid = history.valid.to_numpy(dtype=bool)
    upper = history.upper.to_numpy(dtype=float)
    lower = history.lower.to_numpy(dtype=float)
    x = history["index"].to_numpy()
    ax.plot(x, upper, color="#9a2cbb", linewidth=1.6, label="Upper regression")
    ax.plot(x, lower, color="#1865ba", linewidth=1.6, label="Lower regression")
    ax.fill_between(x, lower, upper, where=valid, color="#748de1", alpha=0.12)
    last = history[history.valid].tail(1)
    if not last.empty:
        row = last.iloc[0]
        ax.text(0.45, 0.98, f"HIGH k={row.k_high:.4f}, R²={row.r2_high:.3f}\nLOW  k={row.k_low:.4f}, R²={row.r2_low:.3f}", transform=ax.transAxes, va="top", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    ticks = np.unique(np.linspace(0, len(frame) - 1, min(9, len(frame)), dtype=int))
    ax.set_xticks(ticks, [str(pd.Timestamp(frame.timestamp.iloc[i]).strftime("%Y-%m-%d %H:%M")) for i in ticks], rotation=30, ha="right")
    # Matplotlib does not reliably include candle patches in autoscaling.
    # Fix both axes from all drawn candle and channel values, with room for edge bars.
    price_values = [frame.low.to_numpy(dtype=float), frame.high.to_numpy(dtype=float), upper, lower]
    if not pivots.empty:
        price_values.append(pivots.price.to_numpy(dtype=float))
    visible_prices = np.concatenate(price_values)
    visible_prices = visible_prices[np.isfinite(visible_prices)]
    bottom, top = float(visible_prices.min()), float(visible_prices.max())
    padding = max((top - bottom) * 0.05, top * 0.002, 1e-6)
    ax.set_ylim(bottom - padding, top + padding)
    # Leave about one day of breathing room on either side of a month-long
    # hourly chart, matching the reference's inset price series.
    x_padding = max(2.0, len(frame) * 0.05)
    ax.set_xlim(-x_padding, len(frame) - 1 + x_padding)
    ax.set(title=f"{data['instrument']} · {data['timeframe']} · {zz['deviation_mode']} deviation {zz['deviation']:g}", xlabel="UTC", ylabel="Price (USDT)")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    chart_path = out / "chart.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    summary = {"instrument": data["instrument"], "timeframe": data["timeframe"], "start_date": data["start_date"], "end_date": data["end_date"],
               "deviation_mode": zz["deviation_mode"], "deviation": zz["deviation"], "atr_period": zz["atr_period"], "min_bars_between_pivots": zz["min_bars_between_pivots"], "depth": zz["depth"],
               "high_pivots_count": ch["high_pivots_count"], "low_pivots_count": ch["low_pivots_count"],
               "candles": len(candles), "gaps": report_gaps(candles, data["timeframe"]), "confirmed_pivots": len(pivots),
               "valid_channel_bars": int(history.valid.sum()), "data_csv": str(csv_path), "pivot_csv": str(pivot_path), "channel_csv": str(history_path), "chart_png": str(chart_path)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return summary
