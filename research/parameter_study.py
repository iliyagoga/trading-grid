"""Reproducible staged, causal parameter screening on cached 1H candles."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml

from src.charting import calculate_chart_history, load_chart_config
from src.channel_discovery import walk_forward
from src.channel_signals import detect_signals, evaluate_signals
from src.trend_health import assess_trend_health
from src.trend_channel import _atr, summarize_channels


OUT = Path("results/parameter_study")
START, END, SPLIT = "2026-04-01", "2026-11-24", pd.Timestamp("2026-09-01", tz="UTC")
GROUPS = [
    {"zigzag.deviation": [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7],
     "zigzag.depth": [5, 10, 15, 20], "zigzag.atr_period": [7, 14, 21, 28],
     "zigzag.min_bars_between_pivots": [3, 5, 10],
     "channel.max_structure_violations": [0, 1, 2, 3],
     "channel.equal_pivot_atr_tolerance": [.1, .2, .3, .5]},
    {"channel.weight_decay": [.3, .4, .5, .6, .7, .8, .9, .95],
     "channel.stability_lambda": [.25, .5, 1, 2, 3, 5],
     "channel.stability_anchor_weight_start": [1, 2, 3],
     "channel.stability_anchor_weight_end": [.25, .5, 1],
     "channel.max_origin_shift_atr": [.25, .5, 1],
     "channel.max_historical_shift_atr": [.5, 1, 2],
     "channel.max_channel_slope_ratio": [1.2, 1.5, 2, 3],
     "channel.min_channel_width_atr": [.25, .5, 1, 2]},
    {"channel.forming_counts": [(2, 2), (2, 3), (3, 2)],
     "channel.confirmed_counts": [(3, 3), (3, 4), (4, 3), (4, 4)],
     "channel.breakout_confirmation_bars": [2, 3, 5, 8, 12],
     "channel.breakout_distance_atr": [.5, 1, 1.5, 2, 3],
     "channel.geometry_horizon_bars": [24, 48, 72, 168],
     "channel.max_breakout_pending_bars": [12, 24, 48, 72, None]},
    {"channel.zone_mode": ["ATR", "RESIDUAL", "HYBRID"],
     "channel.zone_atr_multiplier": [.25, .5, .75, 1, 1.5, 2],
     "channel.residual_metric": ["MAE", "MEDIAN_ABS", "RMSE"],
     "channel.residual_scale": [.5, .75, 1, 1.5, 2],
     "channel.touch_atr_tolerance": [.1, .25, .5],
     "channel.breakout_atr_tolerance": [.1, .2, .5]},
    {"signals.signal_mode": ["REJECTION_INNER", "REJECTION_MID", "REJECTION_CANDLE"],
     "signals.signal_allowed_states": [["FORMING"], ["CONFIRMED"], ["FORMING", "CONFIRMED"]],
     "signals.max_rejection_bars": [1, 2, 3, 5, 8],
     "signals.min_rejection_distance_atr": [0, .1, .25, .5, .75],
     "signals.require_directional_candle": [True, False],
     "signals.max_entry_distance_atr": [.5, 1, 1.5, 2, 3, None],
     "signals.allow_same_candle_rejection": [True, False],
     "signals.rearm_distance_atr": [.5, 1, 1.5, 2]},
    {"signals.enable_trend_health_filter": [True, False],
     "signals.health_healthy_threshold": [.5, .6, .7, .75, .8, .9],
     "signals.health_structure_lookback": [4, 6, 8, 10, 12],
     "signals.health_price_lookback": [12, 24, 48, 72, 168],
     "signals.health_min_inside_ratio": [.5, .6, .7, .8],
     "signals.enable_adaptive_rearm": [True, False],
     "signals.rearm_mode": ["ATR", "CHANNEL_WIDTH", "HYBRID"],
     "signals.rearm_channel_fraction": [.1, .15, .2, .3, .5],
     "signals.min_bars_between_signals": [0, 3, 6, 12, 24]},
]


def set_factor(cfg, key, value):
    section, name = key.split(".")
    if name == "forming_counts":
        cfg[section]["forming_min_high_pivots"], cfg[section]["forming_min_low_pivots"] = value
    elif name == "confirmed_counts":
        cfg[section]["confirmed_min_high_pivots"], cfg[section]["confirmed_min_low_pivots"] = value
    elif name == "max_entry_distance_atr":
        cfg[section]["enable_max_entry_distance"] = value is not None
        if value is not None:
            cfg[section][name] = value
    else:
        cfg[section][name] = value


def get_factor(cfg, key):
    section, name = key.split(".")
    if name == "forming_counts":
        return (cfg[section]["forming_min_high_pivots"], cfg[section]["forming_min_low_pivots"])
    if name == "confirmed_counts":
        return (cfg[section]["confirmed_min_high_pivots"], cfg[section]["confirmed_min_low_pivots"])
    if name == "max_entry_distance_atr":
        return cfg[section][name] if cfg[section]["enable_max_entry_distance"] else None
    return cfg[section][name]


def applicable(cfg, key):
    if key.endswith("zone_atr_multiplier"):
        return cfg["channel"]["zone_mode"] != "RESIDUAL"
    if key.endswith(("residual_metric", "residual_scale")):
        return cfg["channel"]["zone_mode"] != "ATR"
    if key.endswith("rearm_distance_atr"):
        return not cfg["signals"]["enable_adaptive_rearm"] or cfg["signals"]["rearm_mode"] != "CHANNEL_WIDTH"
    if key.endswith(("rearm_mode", "rearm_channel_fraction", "min_bars_between_signals")):
        return cfg["signals"]["enable_adaptive_rearm"]
    if key.endswith(("health_healthy_threshold", "health_structure_lookback", "health_price_lookback", "health_min_inside_ratio")):
        return cfg["signals"]["enable_trend_health_filter"]
    return True


def channel_metrics(frame, cfg, cache):
    data, end, pivots, versions, history = calculate_chart_history(cfg, frame, cache=cache)
    atr = cache[("atr", cfg["zigzag"]["atr_period"])]
    channels = summarize_channels(versions, end, history)
    forecasts = pd.DataFrame(walk_forward(data, [v for v in versions if v.state == "CONFIRMED"], cfg, atr))
    if not forecasts.empty:
        forecasts = forecasts[(forecasts.horizon == 24) & forecasts.complete]
        forecasts = forecasts.assign(period=np.where(forecasts.formed_index < data.timestamp.searchsorted(SPLIT), "train", "test"))
        # Avoid counting many near-identical updates of one channel as independent forecasts.
        forecasts = forecasts.sort_values("formed_index").drop_duplicates(["channel_id", "period", "formed_index"])
    rows = {}
    for period, mask in (("train", data.timestamp < SPLIT), ("test", data.timestamp >= SPLIT)):
        sub = forecasts[forecasts.period == period] if not forecasts.empty else forecasts
        state = history.loc[mask, "state"]
        initial = [c for c in channels if c["confirmed_at_index"] is not None and
                   ((data.timestamp.iloc[c["confirmed_at_index"]] < SPLIT) == (period == "train"))]
        width = []
        for v in versions:
            if v.state != "CONFIRMED" or not ((data.timestamp.iloc[v.formed_index] < SPLIT) == (period == "train")):
                continue
            a = atr[v.formed_index]
            if np.isfinite(a) and a > 0:
                width.append((v.k_high * v.formed_index + v.b_high - v.k_low * v.formed_index - v.b_low) / a)
        coverage = float(sub.close_inside_pct.mean()) if len(sub) else np.nan
        outside = float(sub.mean_zone_distance_atr.mean()) if len(sub) else np.nan
        breakout = float((sub.zone_breakouts > 0).mean()) if len(sub) else np.nan
        median_width = float(np.median(width)) if width else np.nan
        confirmed_pct = float(state.eq("CONFIRMED").mean()) if len(state) else 0
        delay = float(np.median([c["confirmation_delay_bars"] for c in initial])) if initial else np.nan
        # Width and forecast breakouts prevent selecting trivially huge channels.
        score = (coverage / 100 - .18 * breakout - .05 * outside - .035 * min(median_width, 10)
                 + .15 * confirmed_pct - .00008 * min(delay, 2000)) if len(sub) >= 10 and len(initial) >= 4 else np.nan
        rows[period] = dict(score=score, confirmed=len(initial), forecast_samples=len(sub),
                            coverage=coverage, breakout_rate=breakout, outside_atr=outside,
                            width_atr=median_width, confirmed_pct=100 * confirmed_pct, delay_bars=delay)
    return rows, (data, end, pivots, versions, history)


def signal_metrics(frame, cfg, chart):
    data, end, _, versions, history = chart
    atr = _atr(data, cfg["zigzag"]["atr_period"])
    # Health is calculated from causal channel versions and confirmed pivots.
    from src.trend_channel import classify_pivots
    classified = classify_pivots(data, chart[2], cfg["zigzag"]["atr_period"], cfg["channel"]["equal_pivot_atr_tolerance"])
    health, _ = assess_trend_health(data, history, versions, classified, atr, cfg["signals"])
    signals, _ = detect_signals(data, history, versions, cfg["signals"], cfg["zigzag"]["atr_period"], end, health=health)
    evaluated = evaluate_signals(data, signals, [24])
    rows = {}
    for period, predicate in (("train", lambda i: data.timestamp.iloc[i] < SPLIT),
                              ("test", lambda i: data.timestamp.iloc[i] >= SPLIT)):
        ids = {s["signal_id"] for s in signals if predicate(s["signal_index"])}
        sub = evaluated[evaluated.signal_id.isin(ids) & evaluated.complete]
        n = len(sub)
        hit = float(sub.mid_reached.mean()) if n else np.nan
        broken = float(sub.entry_zone_broken.mean()) if n else np.nan
        edge = float((sub.mfe_atr - sub.mae_atr).median()) if n else np.nan
        score = hit - broken + .1 * max(-3., min(3., edge)) if n >= 10 else np.nan
        rows[period] = dict(signal_score=score, signals=n, mid_hit=hit, entry_breakout=broken, median_mfe_minus_mae_atr=edge)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = load_chart_config("configs/chart.atom-1h.yaml")
    baseline["data"].update(start_date=START, end_date=END)
    frames = {name: pd.read_csv(Path("data") / f"{name}-USDT-SWAP_1H_{START}_{END}.csv", parse_dates=["timestamp"])
              for name in ("ATOM", "AAVE")}
    base = deepcopy(baseline)
    cache = {}
    records = []
    chart_cache = {}
    for stage, group in enumerate(GROUPS, 1):
        for key, values in group.items():
            if not applicable(base, key):
                records.append(dict(stage=stage, factor=key, value="SKIPPED_INAPPLICABLE"))
                continue
            local = []
            for value in values:
                cfg = deepcopy(base)
                set_factor(cfg, key, value)
                if cfg["channel"]["forming_min_high_pivots"] > cfg["channel"]["confirmed_min_high_pivots"] or cfg["channel"]["forming_min_low_pivots"] > cfg["channel"]["confirmed_min_low_pivots"]:
                    continue
                if cfg["signals"]["health_healthy_threshold"] < cfg["signals"]["health_weakening_threshold"]:
                    continue
                chart_key = json.dumps([cfg["zigzag"], cfg["channel"]], sort_keys=True)
                if chart_key not in chart_cache:
                    chart_cache[chart_key] = channel_metrics(frames["ATOM"], cfg, cache)
                cm, chart = chart_cache[chart_key]
                sm = signal_metrics(frames["ATOM"], cfg, chart) if stage >= 5 else None
                metric = sm if sm is not None else cm
                row = dict(stage=stage, factor=key, value=json.dumps(value),
                           **{f"train_{k}": v for k, v in metric["train"].items()},
                           **{f"test_{k}": v for k, v in metric["test"].items()})
                records.append(row)
                local.append((row, value))
            primary = "train_signal_score" if stage >= 5 else "train_score"
            valid = [(r, v) for r, v in local if pd.notna(r.get(primary))]
            if valid:
                winner = max(valid, key=lambda rv: rv[0][primary])
                set_factor(base, key, winner[1])
            pd.DataFrame(records).to_csv(OUT / "screening.csv", index=False)
            print(f"stage={stage} {key} winner={get_factor(base,key)}", flush=True)
    (OUT / "train_selected_atom.yaml").write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    report = {}
    for name in frames:
        cfg = deepcopy(base)
        cfg["data"]["instrument"] = name + "-USDT-SWAP"
        cm, chart = channel_metrics(frames[name], cfg, {})
        sm = signal_metrics(frames[name], cfg, chart)
        report[name] = {"channels": cm, "signals": sm}
    def finite(value):
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    report = finite(report)
    (OUT / "holdout.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
