"""Early channel diagnostics and causal, fixed-version research exports."""
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .channel_signals import _atr as signal_atr, detect_signals, evaluate_signals, signal_statistics
from .regression_zones import geometry
from .trend_channel import _atr, summarize_channels
from .trend_health import assess_trend_health


GRID = {
    "deviation": (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5),
    "depth": (5, 10, 15),
    "max_structure_violations": (1, 2),
    "max_channel_slope_ratio": (1.5, 2.0),
    "stability_lambda": (.5, 1., 2.),
}
MATRIX = {
    "test_1": (5.5, ["CONFIRMED"]),
    "test_2": (3.5, ["CONFIRMED"]),
    "test_3": (3.5, ["FORMING"]),
    "test_4": (3.5, ["FORMING", "CONFIRMED"]),
}
CANDIDATE_COLUMNS = ("index time direction structure_start_index high_count low_count violations geometry_valid "
                     "reason confirmation_reason selected").split()
BREAKOUT_COLUMNS = ("index time channel_id version_id direction duration_bars consecutive_closes "
                    "distance distance_atr max_distance conditions_met reason").split()


def walk_forward(frame, versions, cfg, atr=None):
    """Start at the next candle, even when a later version becomes active."""
    ch, zz = cfg["channel"], cfg["zigzag"]
    horizons = ch["channel_forecast_horizons"]
    atr = _atr(frame, zz["atr_period"]) if atr is None else atr
    high, low, close = (frame[key].to_numpy() for key in ("high", "low", "close"))
    for v in versions:
        start = v.formed_index + 1
        end = min(start + max(horizons), len(frame))
        indices = np.arange(start, end)
        bounds = geometry(v, indices)
        valid = bounds["upper_inner"] > bounds["lower_inner"]
        crossed = np.flatnonzero(~valid)
        usable = int(crossed[0]) if crossed.size else len(indices)
        ub, lb = bounds["upper_outer"], bounds["lower_outer"]
        top, bottom = (close[start:end], close[start:end]) if ch["touch_mode"] == "close_touch" else (high[start:end], low[start:end])
        upper_touch = (top >= bounds["upper_inner"]) & (bottom <= ub)
        lower_touch = (top >= lb) & (bottom <= bounds["lower_inner"])
        tolerance = ch["breakout_atr_tolerance"] * np.nan_to_num(atr[start:end], nan=0.)
        outside = np.maximum(np.maximum(close[start:end] - ub, lb - close[start:end]), 0.)
        breakout = outside > tolerance
        inside = (bounds["lower_mid"] <= close[start:end]) & (close[start:end] <= bounds["upper_mid"])
        def first_hit(mask, count):
            hits = np.flatnonzero(mask[:count])
            return int(hits[0]) + 1 if hits.size else None
        for horizon in horizons:
            count = min(horizon, usable)
            distance_atr = np.divide(outside[:count], atr[start:start + count],
                                     out=np.full(count, np.nan), where=atr[start:start + count] > 0)
            finite = distance_atr[np.isfinite(distance_atr)]
            yield {"version_id": v.version_id, "channel_id": v.channel_id, "state": v.state,
                   "formed_index": v.formed_index, "forecast_start_index": start,
                   "horizon": horizon, "evaluated_candles": count, "complete": count == horizon,
                   "status": "complete" if count == horizon else "zones_crossed" if count < min(horizon, len(indices)) else "end_of_history",
                   "close_inside_pct": float(100 * inside[:count].mean()) if count else None,
                   "outer_inside_pct": float(100 * (outside[:count] == 0).mean()) if count else None,
                   "mean_zone_distance_price": float(outside[:count].mean()) if count else None,
                   "mean_zone_distance_atr": float(finite.mean()) if len(finite) else None,
                   "upper_zone_touches": int(upper_touch[:count].sum()),
                   "lower_zone_touches": int(lower_touch[:count].sum()), "zone_breakouts": int(breakout[:count].sum()),
                   "bars_to_first_touch": first_hit(upper_touch | lower_touch, count),
                   "bars_to_first_breakout": first_hit(breakout, count)}


def detection_metrics(versions, history, end, diagnostics, signals, late_bars):
    channels = summarize_channels(versions, end, history.iloc[:end])
    forming = [c for c in channels if c["had_forming"]]
    confirmed = [c for c in channels if c["confirmed_at_index"] is not None]
    closed_quickly = [c for c in confirmed if c["completed_at_index"] is not None
                      and c["completed_at_index"] - c["confirmed_at_index"] <= late_bars]
    states = history.state.iloc[:end]
    counts = states.value_counts()
    rejected = [item for item in diagnostics.get("candidates", []) if item.get("reason")]
    reasons = Counter(item["reason"] for item in rejected)
    delays = {
        "forming_delay": [c["forming_delay_bars"] for c in forming],
        "confirmation_delay": [c["confirmation_delay_bars"] for c in confirmed],
        "confirmed_duration": [int(((history.channel_id.iloc[:end] == c["channel_id"])
                                    & (states == "CONFIRMED")).sum()) for c in confirmed],
    }
    streaks = []
    for _, streak in states.eq("BREAKOUT_PENDING").groupby(states.ne(states.shift()).cumsum()):
        if streak.iloc[0]:
            streaks.append(len(streak))
    delays["breakout_pending_duration"] = streaks
    row = {
        "channels": len(channels), "forming_channels": len(forming), "confirmed_channels": len(confirmed),
        "direct_confirmations": sum(not c["had_forming"] for c in confirmed),
        "forming_to_confirmed_pct": 100 * sum(c["confirmed_at_index"] is not None for c in forming) / len(forming) if forming else None,
        "confirmed_near_completion": len(closed_quickly), "late_confirmation_bars": late_bars,
        "late_channel_ids": json.dumps([c["channel_id"] for c in closed_quickly]),
        "invalid_candidates": sum(item["reason"] not in ("LOWER_RANK", "ACTIVE_CONFIRMED_CHANNEL") for item in rejected),
        "rejection_reasons": json.dumps(dict(reasons), sort_keys=True),
        "signals_per_channel": len(signals) / len(channels) if channels else None,
        "signals_per_1000_candles": 1000 * len(signals) / end,
        "signal_counts_by_channel": json.dumps(dict(Counter(s["channel_id"] for s in signals)), sort_keys=True),
        "long": sum(s["signal_type"] == "LONG" for s in signals), "short": sum(s["signal_type"] == "SHORT" for s in signals),
        "forming_signals": sum(s["channel_state_at_signal"] == "FORMING" for s in signals),
        "confirmed_signals": sum(s["channel_state_at_signal"] == "CONFIRMED" for s in signals),
        "max_breakout_pending_bars_observed": max(streaks, default=0),
    }
    for state in ("SEARCHING", "FORMING", "CONFIRMED", "BREAKOUT_PENDING"):
        row[f"{state.lower()}_pct"] = 100 * int(counts.get(state, 0)) / end
    for name, values in delays.items():
        row[f"mean_{name}_bars"] = float(np.mean(values)) if values else None
        row[f"median_{name}_bars"] = float(np.median(values)) if values else None
    return row, {c["channel_id"]: c["completed_at_index"] for c in channels}


def export_discovery(out, cfg, frame, end, versions, history, diagnostics, signals, evaluation, atr=None):
    ch = cfg["channel"]
    diagnostics_rows = diagnostics.get("candidates", [])
    columns = list(dict.fromkeys([*CANDIDATE_COLUMNS, *(key for row in diagnostics_rows for key in row)]))
    candidates = pd.DataFrame(diagnostics_rows, columns=columns)
    candidates.to_csv(out / "channel_candidates.csv", index=False)
    candidates[candidates.reason.notna()].to_csv(out / "candidate_rejections.csv", index=False)
    pd.DataFrame(diagnostics.get("breakouts", []), columns=BREAKOUT_COLUMNS).to_csv(out / "breakout_diagnostics.csv", index=False)
    metrics, completion = detection_metrics(versions, history, end, diagnostics, signals, ch["late_confirmation_bars"])
    pd.DataFrame([metrics]).to_csv(out / "channel_detection_metrics.csv", index=False)
    projections = pd.DataFrame(list(walk_forward(frame, versions, cfg, atr)), columns=[
        "version_id", "channel_id", "state", "formed_index", "forecast_start_index", "horizon",
        "evaluated_candles", "complete", "status", "close_inside_pct", "outer_inside_pct",
        "mean_zone_distance_price", "mean_zone_distance_atr", "upper_zone_touches", "lower_zone_touches",
        "zone_breakouts", "bars_to_first_touch", "bars_to_first_breakout",
    ])
    projections.to_csv(out / "channel_walk_forward.csv", index=False)
    for state in ("FORMING", "CONFIRMED"):
        subset = [s for s in signals if s["channel_state_at_signal"] == state]
        labeled = []
        for signal in subset:
            completed = completion.get(signal["channel_id"])
            labeled.append({"signal_id": signal["signal_id"], "channel_state_at_signal": state,
                            "channel_id": signal["channel_id"], "signal_index": signal["signal_index"],
                            "confirmation_bars": signal["confirmation_bars"],
                            "near_channel_completion": completed is not None and
                            0 <= completed - signal["signal_index"] <= ch["late_confirmation_bars"]})
        meta = pd.DataFrame(labeled, columns=["signal_id", "channel_state_at_signal", "channel_id",
                                            "signal_index", "confirmation_bars", "near_channel_completion"])
        detail = evaluation.merge(meta, on="signal_id", how="inner")
        detail.to_csv(out / f"{state.lower()}_signal_evaluation.csv", index=False)
        stats = []
        for horizon in cfg["signals"]["evaluation_horizons"]:
            for row in signal_statistics(subset, [], evaluation, horizon):
                sample = detail[(detail.horizon == horizon) & detail.complete]
                side = row["side"]
                if side != "ALL":
                    sample = sample[sample.signal_type == side]
                metrics_fields = ("mfe_pct", "mae_pct", "mfe_atr", "mae_atr")
                row.update({f"{key}_{op}": getattr(sample[key], op)() if not sample.empty else None
                            for key in metrics_fields for op in ("mean", "median")})
                row["signals_near_completion"] = sum(x["near_channel_completion"] for x in labeled
                    if side == "ALL" or any(s["signal_id"] == x["signal_id"] and s["signal_type"] == side for s in subset))
                stats.append(row)
        pd.DataFrame(stats).to_csv(out / f"{state.lower()}_signal_summary.csv", index=False)
    return metrics, projections


def _cases(cfg, mode, factors):
    if mode == "matrix":
        for name, (deviation, states) in MATRIX.items():
            settings = deepcopy(cfg)
            settings["zigzag"]["deviation"] = deviation
            settings["channel"].update(weight_decay=.9, stability_lambda=1.)
            settings["signals"].update(signal_allowed_states=states, enable_trend_health_filter=True,
                                       enable_adaptive_rearm=False)
            yield name, settings
        return
    yield "baseline", deepcopy(cfg)
    paths = {key: "zigzag" if key in ("deviation", "depth") else "channel" for key in factors}
    baseline = tuple(cfg[paths[key]][key] for key in factors)
    if mode == "combinations":
        variants = product(*(GRID[key] for key in factors))
    else:
        variants = (baseline[:i] + (value,) + baseline[i+1:]
                    for i, key in enumerate(factors) for value in GRID[key] if value != baseline[i])
    for number, values in enumerate((v for v in variants if v != baseline), 1):
        variant = deepcopy(cfg)
        for key, value in zip(factors, values):
            variant[paths[key]][key] = value
        yield f"case_{number:03d}", variant


def research_channels(frame, cfg, output, mode="one_at_a_time", factors=None):
    from .charting import calculate_chart_history
    factors = tuple(factors or GRID)
    if mode not in ("one_at_a_time", "combinations", "matrix") or any(key not in GRID for key in factors):
        raise ValueError("Invalid discovery mode or factors")
    output = Path(output)
    rows = []
    cache = {}
    channel_cache = {}
    for case, settings in _cases(cfg, mode, factors):
        folder = output / case
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config_used.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        history_key = json.dumps([settings["zigzag"], settings["channel"]], sort_keys=True)
        if history_key not in channel_cache:
            diagnostics = {"candidates": [], "breakouts": []}
            history_result = calculate_chart_history(settings, frame, diagnostics=diagnostics, cache=cache)
            # The matrix shares one history across its three signal-state variants.
            if mode == "matrix":
                channel_cache[history_key] = history_result, diagnostics
        else:
            history_result, diagnostics = channel_cache[history_key]
        data, end, _, versions, history = history_result
        signals_cfg = settings["signals"]
        atr_period = settings["zigzag"]["atr_period"]
        prefix = data.iloc[:end]
        health, _ = assess_trend_health(prefix, history, versions, diagnostics["classified"],
                                         signal_atr(prefix, atr_period), signals_cfg)
        signals, _ = detect_signals(data, history, versions, signals_cfg, atr_period, end, health=health)
        evaluation = evaluate_signals(data, signals, signals_cfg["evaluation_horizons"])
        metrics, projections = export_discovery(folder, settings, data, end, versions, history, diagnostics,
                                                signals, evaluation, cache.get(("atr", atr_period)))
        quality = projections[projections.complete & projections.state.eq("CONFIRMED")
                              & projections.horizon.eq(settings["channel"]["evaluation_horizon"])]
        coverage = float(quality.close_inside_pct.mean()) if not quality.empty else None
        distance = float(quality.mean_zone_distance_atr.mean()) if not quality.empty else None
        row = {"case": case, **metrics, "forecast_samples": len(quality), "forecast_inside_pct": coverage,
               "forecast_outside_atr": distance,
               "quality_score": coverage / 100 - .15 * distance if coverage is not None and distance is not None else None,
               "config": str(folder / "config_used.yaml"), "signal_allowed_states": ",".join(signals_cfg["signal_allowed_states"])}
        row.update({key: settings["zigzag" if key in ("deviation", "depth") else "channel"][key] for key in GRID})
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output / "parameter_comparison.csv", index=False)
    return result
