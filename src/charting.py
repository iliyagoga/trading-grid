"""Separate historical chart and ZigZag workflow."""
from __future__ import annotations

import json
import hashlib
import math
from functools import lru_cache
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
from .trend_channel import CANDIDATE_WEIGHTS, _atr, build_channel_state, classify_pivots, summarize_channels
from .channel_evaluation import evaluate_forecast, DEFAULT_HORIZONS
from .regression_zones import ZONE_MODES, RESIDUAL_METRICS, TOUCH_MODES
from .channel_signals import (SIGNAL_MODES, _atr as signal_atr, compare_signal_filters,
                              validate_signal_config, detect_signals, evaluate_signals, signal_statistics)
from .trend_health import SCORE_FIELDS, assess_trend_health
from .trade_backtest import validate_trade_config, run_trade_backtest
from .holding_research import run_holding_research

TIMEFRAMES = ("1m", "5m", "15m", "1H", "4H", "1D")


@lru_cache(maxsize=32)
def _current_instrument_spec(instrument: str) -> dict | None:
    from .market_data import fetch_instrument
    try:
        value = fetch_instrument(instrument)
    except (OSError, RuntimeError, ValueError):
        return None
    return {"ctVal": value.ct_val, "ctValCcy": value.ct_val_ccy,
            "lotSz": value.lot_sz, "minSz": value.min_sz, "tickSz": value.tick_sz,
            "ctType": value.ct_type, "base_currency": instrument.split("-")[0]}


def load_chart_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return validate_chart_config(cfg)


def validate_chart_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict) or not isinstance(cfg.get("data"), dict):
        raise ValueError("Chart YAML requires a data mapping")
    cfg["signals"] = validate_signal_config(cfg.get("signals"))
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
        zigzag["deviation"] = float(zigzag.get("deviation", 5.0))
        if not math.isfinite(zigzag["deviation"]) or zigzag["deviation"] <= 0 or (zigzag["deviation_mode"] == "percent" and zigzag["deviation"] >= 100):
            raise ValueError("invalid deviation")
        for section, key, default, minimum in (("zigzag", "atr_period", 14, 1), ("zigzag", "min_bars_between_pivots", 5, 1), ("zigzag", "depth", 10, 1),
                                                ("channel", "forming_min_high_pivots", 2, 2), ("channel", "forming_min_low_pivots", 2, 2),
                                                ("channel", "confirmed_min_high_pivots", 3, 3), ("channel", "confirmed_min_low_pivots", 3, 3),
                                                ("channel", "max_structure_violations", 1, 0)):
            target = cfg.setdefault(section, {})
            if key == "confirmed_min_high_pivots" and key not in target and "min_high_pivots" in target:
                target[key] = target["min_high_pivots"]
            if key == "confirmed_min_low_pivots" and key not in target and "min_low_pivots" in target:
                target[key] = target["min_low_pivots"]
            raw = target.get(key, default)
            if isinstance(raw, bool) or str(raw) != str(int(raw)) or int(raw) < minimum:
                raise ValueError(key)
            target[key] = int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid ZigZag/channel parameter: {exc}") from exc
    channel = cfg.setdefault("channel", {})
    try:
        if channel["forming_min_high_pivots"] > channel["confirmed_min_high_pivots"] or channel["forming_min_low_pivots"] > channel["confirmed_min_low_pivots"]:
            raise ValueError("forming minimum cannot exceed confirmed minimum")
        channel["regression_mode"] = str(channel.get("regression_mode", "STABLE_WLS")).upper()
        if channel["regression_mode"] not in ("WLS", "STABLE_WLS"):
            raise ValueError("regression_mode must be WLS or STABLE_WLS")
        anchor_count = channel.get("stability_anchor_count", 30)
        if isinstance(anchor_count, bool) or str(anchor_count) != str(int(anchor_count)) or int(anchor_count) < 2:
            raise ValueError("stability_anchor_count")
        channel["stability_anchor_count"] = int(anchor_count)
        confirmation = channel.get("breakout_confirmation_bars", 3)
        if isinstance(confirmation, bool) or str(confirmation) != str(int(confirmation)) or int(confirmation) < 1:
            raise ValueError("breakout_confirmation_bars")
        channel["breakout_confirmation_bars"] = int(confirmation)
        horizon = channel.get("geometry_horizon_bars", 24)
        if isinstance(horizon, bool) or str(horizon) != str(int(horizon)) or int(horizon) < 0:
            raise ValueError("geometry_horizon_bars")
        channel["geometry_horizon_bars"] = int(horizon)
        channel["zone_mode"] = str(channel.get("zone_mode", "HYBRID")).upper()
        channel["residual_metric"] = str(channel.get("residual_metric", "MEDIAN_ABS")).upper()
        channel["touch_mode"] = str(channel.get("touch_mode", "wick_touch"))
        if channel["zone_mode"] not in ZONE_MODES or channel["residual_metric"] not in RESIDUAL_METRICS or channel["touch_mode"] not in TOUCH_MODES:
            raise ValueError("zone_mode, residual_metric or touch_mode")
        for key in ("show_zone_mid", "show_zone_inner", "show_zone_outer", "show_zone_fill", "show_zone_width_labels",
                    "enable_geometry_constraints", "show_previous_version", "show_unstabilized_wls", "show_stability_anchors", "show_stability_metrics", "freeze_channel_during_breakout"):
            raw = channel.get(key, key in ("show_zone_mid", "show_zone_inner", "show_zone_outer", "show_zone_fill", "show_zone_width_labels", "enable_geometry_constraints", "show_stability_metrics", "freeze_channel_during_breakout"))
            if isinstance(raw, str):
                if raw.lower() not in ("true", "false", "on", "off", "1", "0"):
                    raise ValueError(key)
                raw = raw.lower() in ("true", "on", "1")
            if not isinstance(raw, bool):
                raise ValueError(key)
            channel[key] = raw
        for key, default in (("weight_decay", 0.9), ("touch_atr_tolerance", 0.25), ("breakout_atr_tolerance", 0.2),
                             ("zone_atr_multiplier", 0.25), ("residual_scale", 1.0),
                             ("stability_lambda", 1.0), ("stability_anchor_weight_start", 2.0),
                             ("stability_anchor_weight_end", 0.5), ("breakout_distance_atr", 1.0), ("max_origin_shift_atr", 0.5),
                             ("max_historical_shift_atr", 1.0), ("min_channel_width_atr", 0.25),
                             ("max_channel_slope_ratio", 5.0)):
            value = float(channel.get(key, default))
            if not math.isfinite(value) or value < 0 or (key == "weight_decay" and not 0 < value <= 1) or (key.startswith("stability_anchor_weight") and value <= 0) or (key == "max_channel_slope_ratio" and value < 1):
                raise ValueError(key)
            channel[key] = value
        slope_limit = channel.get("max_slope_change_atr")
        if slope_limit in (None, "", "None"):
            channel["max_slope_change_atr"] = None
        else:
            slope_limit = float(slope_limit)
            if not math.isfinite(slope_limit) or slope_limit < 0:
                raise ValueError("max_slope_change_atr")
            channel["max_slope_change_atr"] = slope_limit
        raw_horizons = channel.get("evaluation_horizons", list(DEFAULT_HORIZONS))
        if not isinstance(raw_horizons, list) or not raw_horizons:
            raise ValueError("evaluation_horizons")
        horizons = []
        for value in raw_horizons:
            if isinstance(value, bool) or str(value) != str(int(value)) or int(value) < 1:
                raise ValueError("evaluation_horizons")
            horizons.append(int(value))
        channel["evaluation_horizons"] = sorted(set(horizons))
        selected = channel.get("evaluation_horizon", 24)
        if isinstance(selected, bool) or str(selected) != str(int(selected)) or int(selected) < 1:
            raise ValueError("evaluation_horizon")
        channel["evaluation_horizon"] = int(selected)
        if channel["evaluation_horizon"] not in channel["evaluation_horizons"]:
            channel["evaluation_horizons"].append(channel["evaluation_horizon"])
            channel["evaluation_horizons"].sort()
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
    channel["max_breakout_pending_bars"] = (
        None if channel.get("max_breakout_pending_bars") in (None, "") else int(channel["max_breakout_pending_bars"]))
    if channel["max_breakout_pending_bars"] is not None and channel["max_breakout_pending_bars"] < 1:
        raise ValueError("max_breakout_pending_bars must be positive")
    for field, default in (("parallel_candidates", True), ("show_forming_channels", True),
                           ("show_confirmed_channels", True), ("show_rejected_candidates", False),
                           ("show_detection_events", True), ("show_forming_signals", True),
                           ("show_confirmed_signals", True)):
        value = channel.get(field, default)
        if isinstance(value, str) and value.lower() in ("true", "false"):
            value = value.lower() == "true"
        if not isinstance(value, bool):
            raise ValueError(f"{field} must be boolean")
        channel[field] = value
    weights = {**CANDIDATE_WEIGHTS, **channel.get("candidate_weights", {})}
    channel["candidate_weights"] = {key: float(weights[key]) for key in CANDIDATE_WEIGHTS}
    values = channel["candidate_weights"].values()
    if any(not math.isfinite(value) or value < 0 for value in values) or not any(values):
        raise ValueError("Invalid candidate weights")
    for key, default in (("channel_forecast_horizons", list(DEFAULT_HORIZONS)), ("late_confirmation_bars", 24)):
        value = channel.get(key, default)
        channel[key] = list(dict.fromkeys(int(n) for n in value)) if isinstance(default, list) else int(value)
    if (not channel["channel_forecast_horizons"] or min(channel["channel_forecast_horizons"]) < 1
            or channel["late_confirmation_bars"] < 1):
        raise ValueError("Invalid discovery horizons")
    channel.setdefault("view_mode", "CURRENT")
    if channel["view_mode"] not in ("CURRENT", "HISTORICAL", "ALL_CHANNELS"):
        raise ValueError("channel.view_mode must be CURRENT, HISTORICAL or ALL_CHANNELS")
    cfg["trade_backtest"] = validate_trade_config(cfg.get("trade_backtest"))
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


def calculate_chart_history(cfg: dict, candles: pd.DataFrame, *, diagnostics=None, cache=None):
    zz = cfg["zigzag"]
    ch = cfg["channel"]
    if "confirm" in candles:
        candles = candles.loc[pd.to_numeric(candles["confirm"], errors="coerce").eq(1)]
    frame = candles.sort_values("timestamp").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No completed candles for chart calculation")
    build_candles = min(ch["build_period_candles"] or len(frame), len(frame))
    key = ("pivots", build_candles, tuple(sorted(zz.items())), ch["equal_pivot_atr_tolerance"])
    if cache is not None and key in cache:
        pivots, classified = cache[key]
    else:
        pivots = calculate_zigzag(frame.iloc[:build_candles], zz["deviation"], zz["min_bars_between_pivots"],
                                  zz["deviation_mode"], zz["atr_period"], zz["depth"])
        classified = classify_pivots(frame, pivots, zz["atr_period"], ch["equal_pivot_atr_tolerance"])
        if cache is not None:
            cache[key] = (pivots, classified)
    atr_key = ("atr", zz["atr_period"])
    if cache is not None and atr_key not in cache:
        cache[atr_key] = _atr(frame, zz["atr_period"])
    if diagnostics is not None:
        diagnostics["classified"] = classified
    versions, history = build_channel_state(frame, pivots, ch["confirmed_min_high_pivots"], ch["confirmed_min_low_pivots"],
                                            ch["max_structure_violations"], ch["equal_pivot_atr_tolerance"], ch["max_lookback_bars"], zz["atr_period"],
                                            ch["weight_decay"], ch["forming_min_high_pivots"], ch["forming_min_low_pivots"],
                                            ch["zone_mode"], ch["zone_atr_multiplier"], ch["residual_metric"], ch["residual_scale"],
                                            ch["touch_mode"], ch["breakout_atr_tolerance"],
                                            ch["regression_mode"], ch["stability_lambda"], ch["stability_anchor_count"],
                                            ch["stability_anchor_weight_start"], ch["stability_anchor_weight_end"],
                                            ch["enable_geometry_constraints"], ch["max_origin_shift_atr"],
                                            ch["max_historical_shift_atr"], ch["max_slope_change_atr"],
                                            ch["breakout_confirmation_bars"], ch["breakout_distance_atr"],
                                            ch["freeze_channel_during_breakout"], build_candles,
                                            ch["geometry_horizon_bars"], ch["min_channel_width_atr"], ch["max_channel_slope_ratio"],
                                            parallel_candidates=ch.get("parallel_candidates", True),
                                            candidate_weights=ch.get("candidate_weights"),
                                            max_breakout_pending_bars=ch.get("max_breakout_pending_bars"),
                                            diagnostics=diagnostics, classified_pivots=classified,
                                            precomputed_atr=None if cache is None else cache[atr_key])
    return frame, build_candles, pivots, versions, history


def create_chart(cfg: dict, candles: pd.DataFrame | None = None) -> dict:
    data = cfg["data"]
    if candles is None:
        candles, csv_path = download_chart_data(cfg)
    else:
        csv_path = Path(data["cache_dir"]) / f"{data['instrument']}_{data['timeframe']}_{data['start_date']}_{data['end_date']}.csv"
    zz, ch = cfg["zigzag"], cfg["channel"]
    diagnostics = {}
    frame, build_candles, pivots, versions, history = calculate_chart_history(cfg, candles, diagnostics=diagnostics)
    classified = diagnostics["classified"]
    fingerprint = hashlib.sha256(json.dumps({"zigzag": zz, "channel": ch, "signals": cfg["signals"],
                                            "trade_backtest": cfg["trade_backtest"], "used_candles": build_candles}, sort_keys=True).encode()).hexdigest()[:10]
    label = f"{data['instrument']}_{data['timeframe']}_{data['start_date']}_{data['end_date']}_{zz['deviation_mode']}_{zz['deviation']:g}_{ch['regression_mode']}_{ch['view_mode']}_{fingerprint}"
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
    channels = summarize_channels(versions, len(frame), history)
    channels_path = out / "channels.json"
    channels_path.write_text(json.dumps(channels, indent=2, ensure_ascii=False), encoding="utf-8")
    signal_cfg = cfg["signals"]
    health_frame = frame.iloc[:build_candles]
    health, bounces = assess_trend_health(health_frame, history, versions, classified,
                                           signal_atr(health_frame, zz["atr_period"]), signal_cfg)
    modes = SIGNAL_MODES if signal_cfg["signal_enabled"] else (signal_cfg["signal_mode"],)
    horizons = signal_cfg["evaluation_horizons"]
    signal_horizon = 24 if 24 in horizons else horizons[0]
    comparison = []
    for mode in modes:
        detected, events = detect_signals(frame, history, versions, {**signal_cfg, "signal_mode": mode},
                                          zz["atr_period"], build_candles, health=health)
        evaluated = evaluate_signals(frame, detected, horizons)
        for horizon in horizons:
            rows = signal_statistics(detected, events, evaluated, horizon)
            comparison.extend({"signal_mode": mode, **row} for row in rows)
            if mode == signal_cfg["signal_mode"] and horizon == signal_horizon:
                signals, signal_events, signal_eval, signal_stats = detected, events, evaluated, rows
    pd.DataFrame(comparison).to_csv(out / "signal_comparison.csv", index=False)
    (out / "signal_comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8")
    filter_report, filtered_signals = compare_signal_filters(
        frame, history, versions, signal_cfg, zz["atr_period"], build_candles, health)
    rearm_events = [e for e in signal_events if e["event"].startswith("REARM_")]
    health_fields = (
        "index time channel_id version_id direction health_score health_state structure_strength "
        "structure_pivot_count consecutive_structure_violations inside_ratio adverse_breakout_ratio "
        "working_zone_touches working_zone_breakouts max_outside_atr r2_high r2_low slope_ratio "
        "channel_width projected_width_change_ratio width_update_ratio slope_update_atr zones_cross_in_horizon "
        "successful_bounces failed_bounces"
    ).split() + list(SCORE_FIELDS)
    pd.DataFrame(health.values(), columns=health_fields).to_csv(out / "trend_health.csv", index=False)
    bounce_fields = ("channel_id version_id touch_index resolved_index result mfe mae depth_fraction "
                     "bars_since_previous_touch").split()
    pd.DataFrame(bounces, columns=bounce_fields).to_csv(out / "health_bounces.csv", index=False)
    rearm_fields = (
        "event index time side channel_id version_id signal_index price required_distance atr_at_signal "
        "projected_channel_width rearm_level price_movement reason k_high b_high k_low b_low "
        "upper_zone_half_width lower_zone_half_width"
    ).split()
    pd.DataFrame(rearm_events, columns=rearm_fields).to_csv(out / "rearm_events.csv", index=False)
    pd.DataFrame(filter_report).to_csv(out / "filter_comparison.csv", index=False)
    signal_path, signal_eval_path = out / "signals.csv", out / "signal_evaluation.csv"
    touch_path, signal_json_path = out / "touch_events.csv", out / "signals.json"
    signal_columns = ("signal_id channel_id channel_version_id touch_version_id channel_direction signal_type signal_mode "
                      "channel_state_at_signal structure_start_index channel_age_bars high_pivots_count low_pivots_count "
                      "touch_index touch_time touch_price signal_index signal_time signal_price confirmation_bars "
                      "atr_at_touch atr_at_signal zone_inner zone_mid zone_outer zone_width channel_width "
                      "rejection_distance_atr entry_distance_atr distance_to_opposite_zone r2_high r2_low k_high b_high k_low b_low "
                      "upper_zone_half_width lower_zone_half_width").split()
    context_fields = ["health_score", "health_state", *SCORE_FIELDS, "structure_strength",
                      "consecutive_structure_violations"]
    signal_columns += context_fields + [
        "filter_decision", "rearm_mode", "rearm_channel_width", "rearm_required_distance",
        "bars_since_previous_signal", "price_distance_from_previous_signal",
    ]
    filtered_columns = list(dict.fromkeys([*signal_columns, *signal_eval.columns, "configuration", "filter_reason"]))
    pd.DataFrame(filtered_signals, columns=filtered_columns).to_csv(out / "filtered_signals.csv", index=False)
    pd.DataFrame(signals, columns=signal_columns).to_csv(signal_path, index=False)
    signal_eval.to_csv(signal_eval_path, index=False)
    event_columns = list(dict.fromkeys(("event index time channel_id version_id side signal_mode price reason signal_id "
                                       "atr_at_touch k_high b_high k_low b_low upper_zone_half_width "
                                       "lower_zone_half_width").split()))
    pd.DataFrame([e for e in signal_events if not e["event"].startswith("REARM_")],
                 columns=[*event_columns, "touch_index", *context_fields]).to_csv(touch_path, index=False)
    signal_json_path.write_text(json.dumps(signals, indent=2, ensure_ascii=False), encoding="utf-8")
    trade_cfg = cfg["trade_backtest"]
    funding = None
    if trade_cfg["enable_funding"] and trade_cfg.get("funding_csv"):
        funding = pd.read_csv(trade_cfg["funding_csv"], parse_dates=["timestamp"])
    spec = trade_cfg.get("instrument_spec")
    if spec == "AUTO" and trade_cfg["backtest_enabled"]:
        spec = _current_instrument_spec(data["instrument"])
    elif spec is not None:
        spec = {**spec, "base_currency": data["instrument"].split("-")[0]}
    trade_cfg = {**trade_cfg, "instrument_spec": spec}
    trade_result = run_trade_backtest(frame, signals, trade_cfg, history=history,
                                      health=health, funding=funding, spec=spec,
                                      calculation_end=build_candles, output=out / "trade_backtest")
    holding_result = run_holding_research(frame, signals, trade_cfg, history=history,
                                          health=health, funding=funding, spec=spec,
                                          calculation_end=build_candles, output=out / "holding_research")
    if holding_result["enabled"] and trade_cfg["max_holding_bars"] == 72:
        ordinary = trade_result["runs"].get("OPPOSITE_ZONE")
        if ordinary is not None and ordinary["trades"] != holding_result["runs"]["72"]["trades"]:
            raise RuntimeError("72-bar holding study differs from the original OPPOSITE_ZONE backtest")
    from .channel_discovery import export_discovery
    export_discovery(out, cfg, frame, build_candles, versions, history, diagnostics, signals, signal_eval)
    frozen = next((v for v in reversed(versions) if v.formed_index < build_candles and v.active_until_index >= build_candles and v.completed_at_index is None), None)
    evaluation = evaluate_forecast(frame, frozen, build_candles, ch["evaluation_horizons"], zz["atr_period"],
                                   ch["touch_atr_tolerance"], ch["breakout_atr_tolerance"], touch_mode=ch["touch_mode"])
    evaluation_path = out / "forecast_evaluation.csv"
    evaluation.to_csv(evaluation_path, index=False)
    health_ax = None
    if signal_cfg["show_trend_health"]:
        fig, (ax, health_ax) = plt.subplots(2, 1, figsize=(18, 8.6), sharex=True,
                                           gridspec_kw={"height_ratios": [5, 1]})
    else:
        fig, ax = plt.subplots(figsize=(16, 7))
    hover_events = []
    visible_signals = [s for s in signals if ch[f"show_{s['channel_state_at_signal'].lower()}_signals"]]
    for i, bar in frame.iterrows():
        color = "#168a70" if bar.close >= bar.open else "#cf5959"
        ax.vlines(i, bar.low, bar.high, color=color, linewidth=0.7)
        ax.add_patch(Rectangle((i - 0.3, min(bar.open, bar.close)), 0.6, max(abs(bar.close - bar.open), 0.01), facecolor=color, edgecolor=color, linewidth=0.4))
    snapshot_prices = []
    if signal_cfg["show_signal_snapshots"]:
        radius = signal_cfg["signal_snapshot_display_bars"]
        for number, signal in enumerate(visible_signals):
            long_side = signal["signal_type"] == "LONG"
            color = "#16a34a" if long_side else "#d22f35"
            first = max(0, signal["touch_index"] - radius)
            last = min(build_candles - 1, signal["signal_index"] + radius)
            x = np.arange(first, last + 1)
            k, b = ("k_low", "b_low") if long_side else ("k_high", "b_high")
            half_width = signal["lower_zone_half_width" if long_side else "upper_zone_half_width"]
            mid = signal[k] * x + signal[b]
            for offset, style in ((0., "--"), (-half_width, ":"), (half_width, ":")):
                prices = mid + offset
                snapshot_prices.append(prices)
                label = "Signal zone snapshot" if number == 0 and style == "--" else None
                ax.plot(x, prices, linestyle=style, color=color, alpha=.55, linewidth=1.3, label=label, zorder=6)
            ax.fill_between(x, mid - half_width, mid + half_width, color=color, alpha=.10, zorder=5)
    if cfg["signals"]["show_touches"]:
        for side, marker, caption in (("LONG", r"$\uparrow$", "Lower zone touch"),
                                      ("SHORT", r"$\downarrow$", "Upper zone touch")):
            selected = [e for e in signal_events if e["event"] == "TOUCH" and e["side"] == side]
            if selected:
                ax.scatter([e["index"] for e in selected], [e["price"] for e in selected],
                           color="#e2b51d", marker=marker, s=110, zorder=8, label=caption)
    if cfg["signals"]["show_cancellations"]:
        cancelled = [e for e in signal_events if e["event"] == "CANCELLED"]
        if cancelled:
            ax.scatter([e["index"] for e in cancelled], [float(frame.close.iloc[e["index"]]) for e in cancelled],
                       color="#777777", marker="x", s=42, zorder=8, label="Cancelled rejection")
    if signal_cfg["show_signals"]:
        for side, color, marker in (("LONG", "#16a34a", "^"), ("SHORT", "#d22f35", "v")):
            for state in ("FORMING", "CONFIRMED"):
                selected = [s for s in visible_signals if s["signal_type"] == side and s["channel_state_at_signal"] == state]
                if not selected:
                    continue
                ax.scatter([s["signal_index"] for s in selected], [s["signal_price"] for s in selected],
                           facecolors="none" if state == "FORMING" else color, edgecolors=color, linewidths=1.5,
                           marker=marker, s=90, zorder=9, label=f"{side} {state}")
        for signal in visible_signals:
            hover_events.append((signal["signal_index"], signal["signal_price"], signal, "ACCEPTED"))
    if signal_cfg["show_cancellations"]:
        for evt in cancelled:
            previous_signal = next((signal for signal in reversed(signals)
                                    if signal["channel_id"] == evt["channel_id"]
                                    and signal["signal_index"] < evt["index"]), None)
            hover_events.append((evt["index"], evt["price"], {
                **evt, "bars_since_previous_signal": evt["index"] - previous_signal["signal_index"] if previous_signal else None,
                "price_distance_from_previous_signal": abs(evt["price"] - previous_signal["signal_price"]) if previous_signal else None,
            }, evt["reason"]))
    ready_events = [e for e in rearm_events if e["event"] == "REARM_READY"]
    if signal_cfg["show_rearm_points"] and ready_events:
        ax.scatter([e["index"] for e in ready_events], [e["price"] for e in ready_events],
                   color="#0e7490", marker="D", s=32, zorder=9, label="Rearm ready")
    if signal_cfg["show_rearm_level"]:
        levels = {}
        for event in rearm_events:
            if event.get("rearm_level") is not None:
                levels.setdefault(event["signal_index"], []).append(event)
        for number, group in enumerate(levels.values()):
            values = np.array([e["rearm_level"] for e in group])
            snapshot_prices.append(values)
            ax.plot([e["index"] for e in group], values, color="#0e7490", linestyle="--",
                    linewidth=1.1, marker=".", alpha=.75, label="Rearm level" if number == 0 else None)
    if not pivots.empty:
        ax.plot(pivots["index"], pivots.price, color="#d79c18", linewidth=1.5, label="Confirmed ZigZag")
        for kind, color, marker in (("HIGH", "#aa3030", "v"), ("LOW", "#0b7259", "^")):
            points = pivots[pivots.kind == kind]
            ax.scatter(points["index"], points.price, c=color, marker=marker, s=35, label=f"Confirmed {kind}", zorder=3)
        for pivot in classified.itertuples(index=False):
            if pivot.classification:
                ax.annotate(pivot.classification, (pivot.index, pivot.price), xytext=(0, 9 if pivot.kind == "HIGH" else -13), textcoords="offset points", ha="center", fontsize=7, color="#333333")
    plotted_upper, plotted_lower = [], []
    if ch["view_mode"] == "CURRENT":
        shown_versions = [frozen] if frozen is not None else []
    elif ch["view_mode"] == "HISTORICAL":
        shown_versions = [v for v in versions if v.formed_index < build_candles]
    else:
        latest_by_channel = {}
        for version in versions:
            if version.formed_index < build_candles:
                latest_by_channel[version.channel_id] = version
        shown_versions = list(latest_by_channel.values())

    def draw_line(indices, version, style, alpha=1.0, label=None, include_crossing=False):
        x = np.asarray(indices, dtype=float)
        if include_crossing and version.crossing_index is not None and len(x) and x[0] < version.crossing_index <= x[-1] + 1:
            x = np.append(x[x < version.crossing_index], version.crossing_index)
        elif version.crossing_index is not None:
            x = x[x < version.crossing_index]
        if not len(x):
            return
        upper = version.k_high * x + version.b_high
        lower = version.k_low * x + version.b_low
        upper_inner = upper - version.upper_zone_half_width
        upper_outer = upper + version.upper_zone_half_width
        lower_inner = lower + version.lower_zone_half_width
        lower_outer = lower - version.lower_zone_half_width
        valid = upper_inner >= lower_inner - 1e-10
        upper = np.where(valid, upper, np.nan)
        lower = np.where(valid, lower, np.nan)
        plotted_upper.append(np.where(valid, upper_outer, np.nan))
        plotted_lower.append(np.where(valid, lower_outer, np.nan))
        if ch["show_zone_mid"]:
            ax.plot(x, upper, color="#9a2cbb", linewidth=1.6, linestyle=style, alpha=alpha, label=f"Upper mid {label}" if label else None)
            ax.plot(x, lower, color="#1865ba", linewidth=1.6, linestyle=style, alpha=alpha, label=f"Lower mid {label}" if label else None)
        if ch["show_zone_inner"]:
            ax.plot(x, np.where(valid, upper_inner, np.nan), color="#9a2cbb", linewidth=0.9, linestyle=style, alpha=alpha * .75)
            ax.plot(x, np.where(valid, lower_inner, np.nan), color="#1865ba", linewidth=0.9, linestyle=style, alpha=alpha * .75)
        if ch["show_zone_outer"]:
            ax.plot(x, np.where(valid, upper_outer, np.nan), color="#9a2cbb", linewidth=0.9, linestyle=style, alpha=alpha * .75)
            ax.plot(x, np.where(valid, lower_outer, np.nan), color="#1865ba", linewidth=0.9, linestyle=style, alpha=alpha * .75)
        if ch["show_zone_fill"]:
            ax.fill_between(x, lower_outer, lower_inner, where=valid, color="#1865ba", alpha=0.12)
            ax.fill_between(x, upper_inner, upper_outer, where=valid, color="#9a2cbb", alpha=0.12)
            ax.fill_between(x, lower_inner, upper_inner, where=valid, color="#748de1", alpha=0.04)

    shown_versions = [v for v in shown_versions if ch[
        "show_forming_channels" if v.state == "FORMING" else "show_confirmed_channels"]]
    if ch["show_rejected_candidates"]:
        rejects = sorted({row["index"] for row in diagnostics["candidates"]
                          if row.get("geometry_valid") is False})
        if rejects:
            ax.scatter(rejects, frame.close.iloc[rejects], marker=".", color="#9b5673",
                       s=24, alpha=.7, label="Candidate geometry rejected")
    if ch["show_detection_events"]:
        for channel in channels:
            if channel["had_forming"] and ch["show_forming_channels"]:
                i = channel["forming_at_index"]
                ax.annotate(f"F +{channel['forming_delay_bars']}", (i, frame.close.iloc[i]),
                            xytext=(0, 9), textcoords="offset points", color="#a44d10", fontsize=7)
            if channel["confirmed_at_index"] is not None and ch["show_confirmed_channels"]:
                i = channel["confirmed_at_index"]
                ax.annotate(f"C +{channel['confirmation_delay_bars']}", (i, frame.close.iloc[i]),
                            xytext=(0, -13), textcoords="offset points", color="#147752", fontsize=7)
    overview_labels = set()

    def overview_label(label):
        if label in overview_labels:
            return None
        overview_labels.add(label)
        return label

    for j, version in enumerate(shown_versions):
        if ch["view_mode"] == "ALL_CHANNELS":
            end = min(version.active_until_index, build_candles)
            start = version.formed_index
            # Earlier geometry here is an illustration of the latest fit, never an availability interval.
            draw_line(range(version.structure_start_index, min(start + 1, end)), version, ":", .38,
                      "Retrospective fit" if j == 0 else None)
            draw_line(range(start, end), version,
                      "--" if version.state == "FORMING" or (version.breakout_started_at_index is not None
                                                              and version.completed_at_index is None) else "-",
                      0.9, overview_label(version.state))
            if version.breakout_started_at_index is not None and version.breakout_started_at_index >= version.formed_index:
                first = version.breakout_started_at_index
                ax.scatter(first, frame.close.iloc[first], marker="x", s=70, color="#ed7b27", zorder=6,
                           label=overview_label("First breakout"))
                ax.annotate(f"{version.breakout_direction or ''} pending", (first, frame.close.iloc[first]),
                            xytext=(3, 10), textcoords="offset points", fontsize=7, color="#a44d10")
            if version.completed_at_index is not None:
                completed = version.completed_at_index
                draw_line(range(max(completed, version.active_until_index), len(frame)), version, "--", .28,
                          overview_label("Completed projection"))
                if completed < len(frame):
                    ax.scatter(completed, frame.close.iloc[completed], marker="X", s=75, color="#c32626", zorder=6,
                               label=overview_label("Channel completed"))
            ax.text(start, version.k_high * start + version.b_high,
                    f"#{version.channel_id} {version.direction}", fontsize=8, color="#633084")
        elif ch["view_mode"] == "HISTORICAL":
            draw_line(range(version.formed_index, min(version.active_until_index, build_candles)), version,
                      "--" if version.state == "FORMING" else "-", 0.65 if version.state == "FORMING" else 1.0,
                      version.state if j == 0 else None, include_crossing=True)
        else:
            draw_line(range(version.structure_start_index, version.formed_index + 1), version, ":", .38, "Retrospective fit")
            draw_line(range(version.formed_index, build_candles), version,
                      "--" if version.state == "FORMING" else "-", 1.0, "current")
            draw_line(range(max(version.formed_index, build_candles - 1), len(frame)), version, "--", 0.95, "forecast", include_crossing=True)
    if ch["view_mode"] in ("HISTORICAL", "ALL_CHANNELS") and frozen in shown_versions and build_candles < len(frame):
        draw_line(range(max(frozen.formed_index, build_candles - 1), len(frame)), frozen, "--", 0.95, "forecast", include_crossing=True)
    if shown_versions:
        version = shown_versions[-1]
        used = version.high_pivots + version.low_pivots
        weights = version.high_weights + version.low_weights
        maximum_weight = max(weights)
        ax.scatter([p["index"] for p in used], [p["price"] for p in used], s=[25 + 115 * w / maximum_weight for w in weights],
                   facecolors="none", edgecolors="#111111", linewidths=1.0, label="Regression pivots (weight)", zorder=4)
        lifecycle = next(c for c in channels if c["channel_id"] == version.channel_id)
        if ch["view_mode"] == "CURRENT":
            ax.axvspan(version.structure_start_index, version.formed_index, color="#999999", alpha=0.045, label="Current fit shown retrospectively")
            previous = next((v for v in reversed(versions) if v.channel_id == version.channel_id and v.version_id < version.version_id), None)
            if previous is not None and ch["show_previous_version"]:
                xs = np.array([version.structure_start_index, build_candles - 1])
                for slope, intercept, color, label in ((previous.k_high, previous.b_high, "#8844aa", "Previous upper"),
                                                       (previous.k_low, previous.b_low, "#4477aa", "Previous lower")):
                    ax.plot(xs, slope * xs + intercept, color=color, linestyle=":", linewidth=1.0, label=label)
            if ch["show_unstabilized_wls"] and version.baseline_high and version.baseline_low:
                xs = np.array([version.structure_start_index, build_candles - 1])
                for fit, color, label in ((version.baseline_high, "#a55846", "Unstabilized upper"),
                                           (version.baseline_low, "#468c7d", "Unstabilized lower")):
                    ax.plot(xs, fit["slope"] * xs + fit["intercept"], color=color, linestyle="-.", linewidth=1.0, label=label)
            if ch["show_stability_anchors"] and previous is not None and version.stability_high:
                anchor_x = np.asarray(version.stability_high["anchor_indices"])
                ax.scatter(anchor_x, previous.k_high * anchor_x + previous.b_high, s=12, c="#9a2cbb", marker="x", label="Stability anchors", zorder=5)
                ax.scatter(anchor_x, previous.k_low * anchor_x + previous.b_low, s=12, c="#1865ba", marker="x", zorder=5)
            if ch["show_stability_metrics"] and version.stability_high and version.stability_low:
                ax.text(0.45, 0.85, f"Δslope H/L {version.stability_high['slope_change']:.5g}/{version.stability_low['slope_change']:.5g}\nMax historical shift H/L {version.stability_high['max_historical_shift_atr']:.2f}/{version.stability_low['max_historical_shift_atr']:.2f} ATR",
                        transform=ax.transAxes, va="top", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
            ax.axvline(version.formed_index, color="#666666", linestyle="--", linewidth=0.8, label="Latest coefficients available")
        for index, color, caption in ((version.structure_start_index, "#555555", "Structure start"),
                                      (lifecycle["forming_at_index"], "#e6912d", "FORMING"),
                                      (lifecycle["confirmed_at_index"], "#178658", "CONFIRMED")):
            if index is not None and ch["show_detection_events"]:
                ax.axvline(index, color=color, linestyle=":", linewidth=0.8, label=caption)
        quality_high = f"{version.r2_high:.3f}" if version.r2_high is not None else "n/a"
        quality_low = f"{version.r2_low:.3f}" if version.r2_low is not None else "n/a"
        ax.text(0.45, 0.98, f"{version.direction} · {lifecycle['state']} · {version.regression_mode}\nHIGH n={version.high_pivots_count}, R²={quality_high} · LOW n={version.low_pivots_count}, R²={quality_low}",
                transform=ax.transAxes, va="top", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        if ch["show_zone_width_labels"]:
            ax.text(0.45, 0.91, f"{version.zone_mode} zones · upper ±{version.upper_zone_half_width:.4g} · lower ±{version.lower_zone_half_width:.4g}",
                    transform=ax.transAxes, va="top", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    elif ch["view_mode"] == "CURRENT":
        ax.text(0.02, 0.98, "SEARCHING · нет актуального канала",
                transform=ax.transAxes, ha="left", va="top",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    if build_candles < len(frame):
        ax.axvline(build_candles - 0.5, color="#777777", linestyle=":", linewidth=1.2, label="Build period end")
    trade_prices = []
    if trade_result["enabled"] and cfg["trade_backtest"]["show_trades"]:
        selected_run = trade_result["runs"].get(cfg["trade_backtest"]["tp_mode"])
        if selected_run is not None:
            for number, trade in enumerate(selected_run["trades"]):
                first, last = trade["entry_index"], trade["exit_index"]
                if last is None:
                    continue
                side = trade["side"]
                color = "#168a70" if side == "LONG" else "#cf5959"
                exit_color = "#16a34a" if trade["net_pnl"] > 0 else "#b91c1c"
                ax.fill_between([first, last + .5], trade["entry_price"], trade["stop_loss"], color="#ef4444", alpha=.07)
                ax.fill_between([first, last + .5], trade["entry_price"], trade["take_profit"], color="#22c55e", alpha=.06)
                ax.hlines(trade["stop_loss"], first, last + .5, color="#b91c1c", linewidth=.8, linestyle="--",
                          label="Trade SL" if number == 0 else None)
                ax.hlines(trade["take_profit"], first, last + .5, color="#16a34a", linewidth=.8, linestyle="--",
                          label="Trade TP" if number == 0 else None)
                ax.scatter(first, trade["entry_price"], marker="^" if side == "LONG" else "v", color=color,
                           s=65, zorder=10, label=f"Trade {side} entry" if number == 0 else None)
                ax.scatter(last, trade["exit_price"], marker="x", color=exit_color, s=60, zorder=10,
                           label="Trade exit" if number == 0 else None)
                ax.annotate(f"{trade['pnl_pct_margin']:+.1f}% / {trade['realized_r']:+.1f}R",
                            (last, trade["exit_price"]), xytext=(3, 5), textcoords="offset points", fontsize=7,
                            color=exit_color)
                trade_prices.extend((trade["entry_price"], trade["stop_loss"], trade["take_profit"], trade["exit_price"]))
    if holding_result["enabled"] and cfg["trade_backtest"]["show_timeout_extensions"]:
        for number, row in enumerate(holding_result["timeout_analysis"]):
            source = next((trade for trade in holding_result["runs"]["72"]["trades"]
                           if trade["signal_id"] == row["signal_id"]), None)
            if source is None:
                continue
            start = source["exit_index"]
            end_index = next((i for i in range(start, build_candles)
                              if str(frame.timestamp.iloc[i]) == row["extended_exit_time"]), start)
            ax.plot([start, end_index], [source["exit_price"], row["extended_exit_price"]],
                    color="#6366f1", linestyle=":", linewidth=1.4,
                    label="Hypothetical timeout continuation" if number == 0 else None)
            ax.scatter(end_index, row["extended_exit_price"], marker="o", facecolors="none",
                       edgecolors="#6366f1", s=80, zorder=10,
                       label="Hypothetical exit" if number == 0 else None)
    ticks = np.unique(np.linspace(0, len(frame) - 1, min(9, len(frame)), dtype=int))
    ax.set_xticks(ticks, [str(pd.Timestamp(frame.timestamp.iloc[i]).strftime("%Y-%m-%d %H:%M")) for i in ticks], rotation=30, ha="right")
    # Matplotlib does not reliably include candle patches in autoscaling.
    # Fix both axes from all drawn candle and channel values, with room for edge bars.
    price_values = [frame.low.to_numpy(dtype=float), frame.high.to_numpy(dtype=float),
                    np.asarray(trade_prices, dtype=float), *plotted_upper, *plotted_lower, *snapshot_prices]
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
    ax.set(title=f"{data['instrument']} · {data['timeframe']} · {zz['deviation_mode']} deviation {zz['deviation']:g} · {ch['view_mode']} · {ch['regression_mode']}", xlabel="UTC", ylabel="Price (USDT)")
    ax.grid(alpha=0.2)
    if health_ax is None:
        ax.legend(loc="upper right")
    else:
        ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1), fontsize=9)
    if health_ax is not None:
        weakening = signal_cfg["health_weakening_threshold"]
        healthy = signal_cfg["health_healthy_threshold"]
        for bottom, top, color in ((0, weakening, "#ef4444"), (weakening, healthy, "#f59e0b"),
                                   (healthy, 1, "#22c55e")):
            health_ax.axhspan(bottom, top, color=color, alpha=.12)
        scores = [health.get(i, {}).get("health_score") for i in range(build_candles)]
        health_ax.plot(range(build_candles), [np.nan if score is None else score for score in scores],
                       color="#1e3a8a", linewidth=1.15)
        for state, color in (("HEALTHY", "#15803d"), ("WEAKENING", "#a16207"), ("CRITICAL", "#b91c1c")):
            points = [(i, row["health_score"]) for i, row in health.items() if row["health_state"] == state]
            if points:
                x, y = zip(*points)
                health_ax.scatter(x, y, color=color, s=5, zorder=3)
        latest = health.get(build_candles - 1, {})
        state = latest.get("health_state") or "UNAVAILABLE"
        health_ax.set(ylim=(0, 1), ylabel="Health Score", xlabel="UTC")
        health_ax.text(.01, .95, f"Trend Health · {state}", transform=health_ax.transAxes, va="top",
                       bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8})
        health_ax.tick_params(axis="x", labelrotation=30)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
    fig.tight_layout()
    chart_path = out / "chart.png"
    fig.savefig(chart_path, dpi=150)
    markers = []
    for index, price, details, reason in hover_events:
        x, y = fig.transFigure.inverted().transform(ax.transData.transform((index, price)))
        info = {key: details.get(key) for key in context_fields}
        markers.append({"x": float(x * 100), "y": float((1 - y) * 100), "index": int(index), "reason": reason,
                        "side": details.get("signal_type", details.get("side")), "channel_id": details["channel_id"],
                        "version_id": details.get("channel_version_id", details.get("version_id")),
                        "signal_mode": details["signal_mode"], "channel_state": details.get("channel_state_at_signal"), "bars_since_previous_signal": details.get("bars_since_previous_signal"),
                        "price_distance": details.get("price_distance_from_previous_signal"), **info})
    plt.close(fig)
    summary = {"instrument": data["instrument"], "timeframe": data["timeframe"], "start_date": data["start_date"], "end_date": data["end_date"],
               "deviation_mode": zz["deviation_mode"], "deviation": zz["deviation"], "atr_period": zz["atr_period"], "min_bars_between_pivots": zz["min_bars_between_pivots"], "depth": zz["depth"],
               "build_period_candles": ch["build_period_candles"], "used_candles": build_candles,
               "regression_mode": ch["regression_mode"], "weight_decay": ch["weight_decay"],
               "stability_lambda": ch["stability_lambda"], "stability_anchor_count": ch["stability_anchor_count"],
               "enable_geometry_constraints": ch["enable_geometry_constraints"],
               "zone_mode": ch["zone_mode"], "zone_atr_multiplier": ch["zone_atr_multiplier"],
               "residual_metric": ch["residual_metric"], "residual_scale": ch["residual_scale"],
               "touch_mode": ch["touch_mode"],
               "forming_min_high_pivots": ch["forming_min_high_pivots"], "forming_min_low_pivots": ch["forming_min_low_pivots"],
               "confirmed_min_high_pivots": ch["confirmed_min_high_pivots"], "confirmed_min_low_pivots": ch["confirmed_min_low_pivots"],
               "max_structure_violations": ch["max_structure_violations"],
               "equal_pivot_atr_tolerance": ch["equal_pivot_atr_tolerance"], "max_lookback_bars": ch["max_lookback_bars"],
               "touch_atr_tolerance": ch["touch_atr_tolerance"], "breakout_atr_tolerance": ch["breakout_atr_tolerance"],
               "evaluation_horizon": ch["evaluation_horizon"], "view_mode": ch["view_mode"], "channel_versions": len(versions),
               "channel_count": len(channels), "channel_state": str(history.state.iloc[build_candles - 1]),
               "channel_id": frozen.channel_id if frozen is not None else None,
               "direction": shown_versions[-1].direction if shown_versions else None,
               "candles": len(candles), "gaps": report_gaps(candles, data["timeframe"]), "confirmed_pivots": len(pivots),
               "valid_channel_bars": int(history.valid.sum()), "data_csv": str(csv_path), "pivot_csv": str(pivot_path), "classified_csv": str(classified_path),
               "channel_csv": str(history_path), "versions_json": str(versions_path), "channels_json": str(channels_path),
               "evaluation_csv": str(evaluation_path), "evaluation": json.loads(evaluation.to_json(orient="records")),
               "signals_csv": str(signal_path), "signal_evaluation_csv": str(signal_eval_path),
               "touch_events_csv": str(touch_path), "signals_json": str(signal_json_path),
               "signal_statistics": signal_stats, "signal_comparison": comparison,
               "signal_markers": markers,
               "filter_comparison": [row for row in filter_report if row["health_state"] == "ALL"],
               "trade_backtest": {"enabled": trade_result["enabled"],
                                  "comparison": json.loads(trade_result["comparison"].to_json(orient="records")) if trade_result["enabled"] else [],
                                  "files": trade_result.get("files")},
               "holding_research": {"enabled": holding_result["enabled"],
                                    "comparison": holding_result.get("comparison", []),
                                    "directory": holding_result.get("directory")},
               "chart_png": str(chart_path)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return summary
