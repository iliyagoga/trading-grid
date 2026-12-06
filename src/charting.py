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
from .trend_channel import build_channel_state, classify_pivots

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
    zigzag.setdefault("deviation_mode", "percent")
    if zigzag["deviation_mode"] not in ("ATR", "percent"):
        raise ValueError("zigzag.deviation_mode must be ATR or percent")
    try:
        zigzag["deviation"] = float(zigzag.get("deviation", 5.0))
        if not math.isfinite(zigzag["deviation"]) or zigzag["deviation"] <= 0 or (zigzag["deviation_mode"] == "percent" and zigzag["deviation"] >= 100):
            raise ValueError("invalid deviation")
        for section, key, default, minimum in (("zigzag", "atr_period", 14, 1), ("zigzag", "min_bars_between_pivots", 1, 1), ("zigzag", "depth", 1, 1), ("channel", "min_high_pivots", 3, 3), ("channel", "min_low_pivots", 3, 3), ("channel", "max_structure_violations", 1, 0)):
            target = cfg.setdefault(section, {})
            raw = target.get(key, default)
            if isinstance(raw, bool) or str(raw) != str(int(raw)) or int(raw) < minimum:
                raise ValueError(key)
            target[key] = int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid ZigZag/channel parameter: {exc}") from exc
    channel = cfg.setdefault("channel", {})
    try:
        raw_period = channel.get("build_period_candles")
        if raw_period in (None, "", "None"):
            channel["build_period_candles"] = None
        elif isinstance(raw_period, bool) or str(raw_period) != str(int(raw_period)) or int(raw_period) < 1:
            raise ValueError("build_period_candles")
        else:
            channel["build_period_candles"] = int(raw_period)
        tolerance = float(channel.get("equal_pivot_atr_tolerance", 0.2))
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("equal_pivot_atr_tolerance")
        channel["equal_pivot_atr_tolerance"] = tolerance
        raw_lookback = channel.get("max_lookback_bars")
        if raw_lookback in (None, "", "None"):
            channel["max_lookback_bars"] = None
        elif isinstance(raw_lookback, bool) or str(raw_lookback) != str(int(raw_lookback)) or int(raw_lookback) < 1:
            raise ValueError("max_lookback_bars")
        else:
            channel["max_lookback_bars"] = int(raw_lookback)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid channel parameter: {exc}") from exc
    channel.setdefault("view_mode", "CURRENT")
    if channel["view_mode"] not in ("CURRENT", "HISTORICAL"):
        raise ValueError("channel.view_mode must be CURRENT or HISTORICAL")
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
    frame = candles.sort_values("timestamp").reset_index(drop=True)
    build_candles = min(ch["build_period_candles"] or len(frame), len(frame))
    pivots = calculate_zigzag(frame.iloc[:build_candles], zz["deviation"], zz["min_bars_between_pivots"], zz["deviation_mode"], zz["atr_period"], zz["depth"])
    versions, history = build_channel_state(candles, pivots, ch["min_high_pivots"], ch["min_low_pivots"], ch["max_structure_violations"], ch["equal_pivot_atr_tolerance"], ch["max_lookback_bars"], zz["atr_period"])
    classified = classify_pivots(candles, pivots, zz["atr_period"], ch["equal_pivot_atr_tolerance"])
    label = f"{data['instrument']}_{data['timeframe']}_{data['start_date']}_{data['end_date']}_{zz['deviation_mode']}_{zz['deviation']:g}_atr{zz['atr_period']}_spacing{zz['min_bars_between_pivots']}_depth{zz['depth']}_minh{ch['min_high_pivots']}_minl{ch['min_low_pivots']}_v{ch['max_structure_violations']}_eq{ch['equal_pivot_atr_tolerance']:g}_look{ch['max_lookback_bars']}_{ch['view_mode']}"
    out = Path(data["results_dir"]) / "charts" / label
    out.mkdir(parents=True, exist_ok=True)
    pivot_path = out / "pivots.csv"
    pivots.to_csv(pivot_path, index=False)
    classified_path = out / "classified_pivots.csv"
    classified.to_csv(classified_path, index=False)
    history_path = out / "channel_history.csv"
    history.to_csv(history_path, index=False)
    versions_path = out / "channel_versions.json"
    versions_path.write_text(json.dumps([version.as_record() for version in versions], indent=2, ensure_ascii=False), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(16, 7))
    for i, bar in frame.iterrows():
        color = "#168a70" if bar.close >= bar.open else "#cf5959"
        ax.vlines(i, bar.low, bar.high, color=color, linewidth=0.7)
        ax.add_patch(Rectangle((i - 0.3, min(bar.open, bar.close)), 0.6, max(abs(bar.close - bar.open), 0.01), facecolor=color, edgecolor=color, linewidth=0.4))
    if not pivots.empty:
        ax.plot(pivots["index"], pivots.price, color="#d79c18", linewidth=1.5, label="Confirmed ZigZag")
        for kind, color, marker in (("HIGH", "#aa3030", "v"), ("LOW", "#0b7259", "^")):
            points = pivots[pivots.kind == kind]
            ax.scatter(points["index"], points.price, c=color, marker=marker, s=35, label=f"Confirmed {kind}", zorder=3)
        for pivot in classified.itertuples(index=False):
            if pivot.classification:
                ax.annotate(pivot.classification, (pivot.index, pivot.price), xytext=(0, 9 if pivot.kind == "HIGH" else -13), textcoords="offset points", ha="center", fontsize=7, color="#333333")
    plotted_upper, plotted_lower = [], []
    shown_versions = (versions[-1:] if versions and versions[-1].active_until_index == len(frame) else []) if ch["view_mode"] == "CURRENT" else versions
    for version in shown_versions:
        start = version.structure_start_index if ch["view_mode"] == "CURRENT" else version.formed_index
        end = len(frame) if ch["view_mode"] == "CURRENT" else version.active_until_index
        indices = np.arange(start, end)
        if not len(indices):
            continue
        upper = version.k_high * indices + version.b_high
        lower = version.k_low * indices + version.b_low
        valid = upper >= lower
        upper = np.where(valid, upper, np.nan)
        lower = np.where(valid, lower, np.nan)
        plotted_upper.append(upper)
        plotted_lower.append(lower)
        ax.plot(indices, upper, color="#9a2cbb", linewidth=1.6, label="Upper regression" if version is shown_versions[0] else None)
        ax.plot(indices, lower, color="#1865ba", linewidth=1.6, label="Lower regression" if version is shown_versions[0] else None)
        ax.fill_between(indices, lower, upper, where=valid, color="#748de1", alpha=0.12)
    if shown_versions:
        version = shown_versions[-1]
        used = version.high_pivots + version.low_pivots
        ax.scatter([p["index"] for p in used], [p["price"] for p in used], s=85, facecolors="none", edgecolors="#111111", linewidths=1.0, label="Regression pivots", zorder=4)
        ax.axvline(version.structure_start_index, color="#555555", linestyle="--", linewidth=0.8, label="Structure start")
        ax.text(0.45, 0.98, f"{version.direction} · HIGH n={version.high_pivots_count}, R²={version.r2_high:.3f}\nLOW n={version.low_pivots_count}, R²={version.r2_low:.3f}", transform=ax.transAxes, va="top", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    if build_candles < len(frame):
        ax.axvline(build_candles - 0.5, color="#777777", linestyle=":", linewidth=1.2, label="Build period end")
    ticks = np.unique(np.linspace(0, len(frame) - 1, min(9, len(frame)), dtype=int))
    ax.set_xticks(ticks, [str(pd.Timestamp(frame.timestamp.iloc[i]).strftime("%Y-%m-%d %H:%M")) for i in ticks], rotation=30, ha="right")
    # Matplotlib does not reliably include candle patches in autoscaling.
    # Fix both axes from all drawn candle and channel values, with room for edge bars.
    price_values = [frame.low.to_numpy(dtype=float), frame.high.to_numpy(dtype=float), *plotted_upper, *plotted_lower]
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
    ax.set(title=f"{data['instrument']} · {data['timeframe']} · {zz['deviation_mode']} deviation {zz['deviation']:g} · {ch['view_mode']}", xlabel="UTC", ylabel="Price (USDT)")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    chart_path = out / "chart.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    summary = {"instrument": data["instrument"], "timeframe": data["timeframe"], "start_date": data["start_date"], "end_date": data["end_date"],
               "deviation_mode": zz["deviation_mode"], "deviation": zz["deviation"], "atr_period": zz["atr_period"], "min_bars_between_pivots": zz["min_bars_between_pivots"], "depth": zz["depth"],
               "build_period_candles": ch["build_period_candles"], "used_candles": build_candles,
               "min_high_pivots": ch["min_high_pivots"], "min_low_pivots": ch["min_low_pivots"], "max_structure_violations": ch["max_structure_violations"],
               "equal_pivot_atr_tolerance": ch["equal_pivot_atr_tolerance"], "max_lookback_bars": ch["max_lookback_bars"],
               "view_mode": ch["view_mode"], "channel_versions": len(versions), "direction": shown_versions[-1].direction if shown_versions else None,
               "candles": len(candles), "gaps": report_gaps(candles, data["timeframe"]), "confirmed_pivots": len(pivots),
               "valid_channel_bars": int(history.valid.sum()), "data_csv": str(csv_path), "pivot_csv": str(pivot_path), "classified_csv": str(classified_path),
               "channel_csv": str(history_path), "versions_json": str(versions_path), "chart_png": str(chart_path)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return summary
