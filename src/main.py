from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import pandas as pd

from .config import load_config
from .market_data import fetch_funding, fetch_instrument, load_or_fetch, report_gaps
from .backtest import Backtester
from .reporting import write_report, _json_safe


def _warmup_start(cfg: dict) -> str:
    start = pd.Timestamp(cfg["data"]["start_date"], tz="UTC")
    research = cfg.get("research", {})
    hours = max([float(cfg["grid"].get("lookback_hours", int(cfg["grid"].get("lookback_candles", 288)) * 5 / 60)), *map(float, research.get("lookback_hours", []))])
    mins = int(hours * 60) + max({"5m": 5, "15m": 15, "1h": 60}[str(x).lower()] for x in research.get("analysis_timeframes", [cfg["grid"].get("analysis_timeframe", "5m")]))
    return (start - pd.Timedelta(mins, unit="min")).strftime("%Y-%m-%d")


def _datasets(cfg: dict, instrument: str):
    d = cfg["data"]; start = _warmup_start(cfg); cache = d["cache_dir"]
    five = load_or_fetch(instrument, d["timeframe"], start, d["end_date"], cache)
    one = load_or_fetch(instrument, d["execution_timeframe"], start, d["end_date"], cache)
    fpath = Path(cache) / f"{instrument}_funding_{start}_{d['end_date']}.csv"
    if fpath.exists():
        funding = pd.read_csv(fpath, parse_dates=["timestamp"]); funding["timestamp"] = pd.to_datetime(funding.timestamp, utc=True)
        if funding.empty:
            funding = fetch_funding(instrument, start, d["end_date"])
            funding.to_csv(fpath, index=False)
    else:
        funding = fetch_funding(instrument, start, d["end_date"])
        fpath.parent.mkdir(parents=True, exist_ok=True); funding.to_csv(fpath, index=False)
    return five, one, funding


def _analysis_bars(one: pd.DataFrame, timeframe: str, five: pd.DataFrame | None = None) -> pd.DataFrame:
    if timeframe == "5m":
        return five.copy() if five is not None else one.copy()
    minutes = {"15m": 15, "1h": 60}[timeframe]
    frame = one.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame = frame.set_index("timestamp").sort_index()
    rule = f"{minutes}min"
    out = frame.resample(rule, origin="epoch", label="left", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), samples=("close", "count"),
    )
    return out[out.samples == minutes].drop(columns="samples").reset_index()


def _instrument_spec(cfg: dict, instrument: str):
    cache = Path(cfg["data"]["cache_dir"]); spec_file = cache / f"{instrument}_spec.json"
    if spec_file.exists():
        from .models import InstrumentSpec
        return InstrumentSpec(**json.loads(spec_file.read_text(encoding="utf-8")))
    spec = fetch_instrument(instrument)
    cache.mkdir(parents=True, exist_ok=True)
    spec_file.write_text(json.dumps(spec.__dict__, indent=2), encoding="utf-8")
    return spec


def cmd_download(cfg: dict, instrument: str) -> None:
    five, one, funding = _datasets(cfg, instrument)
    print(f"{instrument}: 5m={len(five)} candles ({report_gaps(five, cfg['data']['timeframe'])} gaps), 1m={len(one)} candles ({report_gaps(one, cfg['data']['execution_timeframe'])} gaps), funding={len(funding)} records")
    try:
        spec = fetch_instrument(instrument)
        spec_path = Path(cfg["data"]["cache_dir"]) / f"{instrument}_spec.json"
        spec_path.write_text(json.dumps(spec.__dict__, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"WARNING: instrument specification unavailable: {exc}")
    if cfg["backtest"].get("funding_enabled") and len(funding) == 0:
        print("WARNING: no funding records; funding will be treated as zero")


def cmd_run(cfg: dict, instrument: str, selected_model: str | None = None) -> None:
    five, one, funding = _datasets(cfg, instrument)
    spec = _instrument_spec(cfg, instrument)
    start = pd.Timestamp(cfg["data"]["start_date"], tz="UTC"); end = pd.Timestamp(cfg["data"]["end_date"], tz="UTC")
    analysis_tf = cfg["grid"].get("analysis_timeframe", cfg["data"]["timeframe"])
    analysis = _analysis_bars(one, analysis_tf, five)
    analysis = analysis[analysis.timestamp < end].copy()
    one = one[(one.timestamp < end)].copy()
    execution = one[(one.timestamp >= start) & (one.timestamp < end)].copy()
    models = [selected_model] if selected_model else cfg["backtest"].get("execution_models", ["high_first", "low_first", "conservative"])
    outputs = []
    for mode in models:
        engine = Backtester(cfg, spec, mode)
        result = engine.run(analysis, execution, funding)
        out = Path(cfg["data"]["results_dir"]) / instrument / mode
        chart_bars = analysis[(analysis.timestamp >= start) & (analysis.timestamp < end)]
        write_report(result, out, cfg, chart_bars, mode)
        brief = {k: v for k, v in result.items() if k not in {"trades", "cycles", "equity"}}
        print(json.dumps({"instrument": instrument, "model": mode, **brief}, indent=2, default=str, allow_nan=True))
        outputs.append({"instrument": instrument, "model": mode, **brief})
    base = Path(cfg["data"]["results_dir"]) / instrument
    (base / "comparison.json").write_text(json.dumps(_json_safe(outputs), indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(outputs).drop(columns=["trades", "cycles", "equity"], errors="ignore").to_csv(base / "comparison.csv", index=False)
    n = len(funding)
    if cfg["backtest"].get("funding_enabled") and n == 0:
        print("WARNING: funding is enabled but no historical rates were available. Reported funding is zero and results are incomplete.")
    elif n and (pd.to_datetime(funding.timestamp, utc=True).min() > start or pd.to_datetime(funding.timestamp, utc=True).max() < end):
        print("WARNING: funding history does not cover the full backtest interval. Missing timestamps are treated as zero.")


def cmd_study(cfg: dict, instrument: str, selected_model: str | None = None, selected_factor: str | None = None) -> None:
    five, one, funding = _datasets(cfg, instrument)
    spec = _instrument_spec(cfg, instrument)
    start = pd.Timestamp(cfg["data"]["start_date"], tz="UTC"); end = pd.Timestamp(cfg["data"]["end_date"], tz="UTC")
    one = one[one.timestamp < end].copy()
    execution = one[one.timestamp >= start].copy()
    research, base_grid = cfg.get("research", {}), cfg["grid"]
    baseline = {
        "lookback_hours": float(base_grid.get("lookback_hours", int(base_grid.get("lookback_candles", 288)) * 5 / 60)),
        "grid_count": int(base_grid["grid_count"]),
        "boundary_extension_pct": float(base_grid.get("boundary_extension_pct", 0)),
        "cooldown_minutes": int(base_grid.get("cooldown_minutes", base_grid.get("cooldown_candles", 0))),
        "analysis_timeframe": str(base_grid.get("analysis_timeframe", "5m")),
    }
    variants = [{"factor": "baseline", "value": "baseline", "params": baseline}]
    dimensions = [
        ("lookback_hours", research.get("lookback_hours", [6, 12, 24, 48, 72, 168])),
        ("grid_count", research.get("grid_counts", [5, 10, 15, 20, 30])),
        ("boundary_extension_pct", research.get("boundary_extension_pct", [0, 10, 20, 30])),
        ("cooldown_minutes", research.get("cooldown_minutes", [0, 15, 30, 60, 120])),
        ("analysis_timeframe", research.get("analysis_timeframes", ["5m", "15m", "1h"])),
    ]
    seen = {tuple(baseline[k] for k in baseline)}
    for factor, values in dimensions:
        if selected_factor and factor != selected_factor:
            continue
        for value in values:
            params = {**baseline, factor: value}
            key = tuple(params[k] for k in baseline)
            if key in seen:
                continue
            seen.add(key)
            variants.append({"factor": factor, "value": value, "params": params})
    models = [selected_model] if selected_model else cfg["backtest"].get("execution_models", ["high_first", "low_first", "conservative"])
    outputs = []
    total = len(variants) * len(models)
    done = 0
    analysis_cache = {}
    for variant in variants:
        params = variant["params"]
        timeframe = params["analysis_timeframe"]
        if timeframe not in analysis_cache:
            analysis_cache[timeframe] = _analysis_bars(one, timeframe, five)
        analysis = analysis_cache[timeframe]
        for mode in models:
            run_cfg = deepcopy(cfg)
            run_grid = run_cfg["grid"]
            run_grid.update(params)
            run_grid["lookback_candles"] = round(params["lookback_hours"] * 60 / {"5m": 5, "15m": 15, "1h": 60}[timeframe])
            engine = Backtester(run_cfg, spec, mode)
            result = engine.run(analysis[analysis.timestamp < end].copy(), execution, funding)
            outputs.append({"instrument": instrument, "execution_model": mode, "factor": variant["factor"], "parameter_value": variant["value"], **params, **{k: v for k, v in result.items() if k not in {"trades", "cycles", "equity"}}})
            done += 1
            if done % 10 == 0 or done == total:
                print(f"Study {done}/{total}: {instrument}", flush=True)
    out = Path(cfg["data"]["results_dir"]) / instrument / "parameter_study"
    out.mkdir(parents=True, exist_ok=True)
    study = pd.DataFrame(outputs)
    study.to_csv(out / "parameter_study.csv", index=False)
    (out / "parameter_study.json").write_text(json.dumps(_json_safe(outputs), indent=2, allow_nan=False, default=str), encoding="utf-8")
    metric_columns = ["return_pct", "grid_pnl", "grid_wins_total", "breakout_pnl", "breakout_loss_total", "fees_total", "funding_total", "avg_cycle_hours", "avg_profitable_grid_trades_before_breakout", "win_rate_cycles_pct"]
    summary = study.groupby(["factor", "parameter_value"], dropna=False)[metric_columns].agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(out / "parameter_study_summary.csv", index=False)
    meta = {"method": "one_factor_at_a_time", "variants": len(variants), "execution_models": models, "initial_parameters": baseline, "data_start": start.isoformat(), "data_end_exclusive": end.isoformat(), "note": "Each factor is varied independently around the initial configuration; this is a sensitivity study, not a jointly optimized grid."}
    (out / "study_design.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def cmd_monthly(cfg: dict, instrument: str, months: int = 3, selected_model: str | None = None) -> None:
    if months < 1:
        raise ValueError("months must be positive")
    start = pd.Timestamp(cfg["data"]["start_date"], tz="UTC")
    if start.day != 1:
        raise ValueError("monthly runs require start_date on the first day of a month")
    boundaries = pd.date_range(start, periods=months + 1, freq="MS")
    fetch_cfg = deepcopy(cfg)
    fetch_cfg["data"]["end_date"] = boundaries[-1].strftime("%Y-%m-%d")
    five, one, funding = _datasets(fetch_cfg, instrument)
    spec = _instrument_spec(fetch_cfg, instrument)
    models = [selected_model] if selected_model else cfg["backtest"].get("execution_models", ["high_first", "low_first", "conservative"])
    candidates = cfg.get("research", {}).get("monthly_candidates", {})
    scenarios = [("baseline", {})]
    if instrument in candidates:
        scenarios.append(("january_candidate", candidates[instrument]))
    rows = []
    for month_start, month_end in zip(boundaries[:-1], boundaries[1:]):
        execution = one[(one.timestamp >= month_start) & (one.timestamp < month_end)].copy()
        for scenario, overrides in scenarios:
            run_cfg = deepcopy(cfg)
            run_cfg["grid"].update(overrides)
            timeframe = run_cfg["grid"].get("analysis_timeframe", "5m")
            analysis = _analysis_bars(one, timeframe, five)
            analysis = analysis[analysis.timestamp < month_end].copy()
            for mode in models:
                result = Backtester(run_cfg, spec, mode).run(analysis, execution, funding)
                rows.append({"instrument": instrument, "month": month_start.strftime("%Y-%m"), "scenario": scenario, "execution_model": mode, **{k: v for k, v in result.items() if k not in {"trades", "cycles", "equity"}}})
        print(f"Monthly {instrument}: {month_start.strftime('%Y-%m')} complete", flush=True)
    out = Path(cfg["data"]["results_dir"]) / instrument
    out.mkdir(parents=True, exist_ok=True)
    stem = f"monthly_{boundaries[0].strftime('%Y-%m')}_to_{boundaries[-2].strftime('%Y-%m')}"
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"{stem}.csv", index=False)
    metrics = ["net_pnl", "return_pct", "grid_pnl", "breakout_pnl", "breakout_loss_total", "fees_total", "funding_total", "avg_cycle_hours", "avg_profitable_grid_trades_before_breakout", "win_rate_cycles_pct", "trade_count", "cycle_count"]
    summary = frame.groupby(["instrument", "month", "scenario"])[metrics].agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(out / f"{stem}_summary.csv", index=False)
    overall_rows = []
    full_execution = one[(one.timestamp >= boundaries[0]) & (one.timestamp < boundaries[-1])].copy()
    for scenario, overrides in scenarios:
        run_cfg = deepcopy(cfg)
        run_cfg["grid"].update(overrides)
        timeframe = run_cfg["grid"].get("analysis_timeframe", "5m")
        analysis = _analysis_bars(one, timeframe, five)
        analysis = analysis[analysis.timestamp < boundaries[-1]].copy()
        for mode in models:
            result = Backtester(run_cfg, spec, mode).run(analysis, full_execution, funding)
            overall_rows.append({"instrument": instrument, "period": f"{boundaries[0].strftime('%Y-%m')}_to_{boundaries[-2].strftime('%Y-%m')}", "scenario": scenario, "execution_model": mode, **{k: v for k, v in result.items() if k not in {"trades", "cycles", "equity"}}})
    pd.DataFrame(overall_rows).to_csv(out / f"{stem}_overall.csv", index=False)


def cmd_compound(cfg: dict, instrument: str, months: int = 6, selected_model: str | None = None) -> None:
    if months < 1:
        raise ValueError("months must be positive")
    start = pd.Timestamp(cfg["data"]["start_date"], tz="UTC")
    if start.day != 1:
        raise ValueError("compound runs require start_date on the first day of a month")
    boundaries = pd.date_range(start, periods=months + 1, freq="MS")
    run_cfg = deepcopy(cfg)
    run_cfg["data"]["end_date"] = boundaries[-1].strftime("%Y-%m-%d")
    run_cfg["trading"]["reinvest"] = True
    five, one, funding = _datasets(run_cfg, instrument)
    spec = _instrument_spec(run_cfg, instrument)
    execution = one[(one.timestamp >= start) & (one.timestamp < boundaries[-1])].copy()
    expected_minutes = int((boundaries[-1] - start) / pd.Timedelta(1, unit="min"))
    if len(execution) != expected_minutes or report_gaps(execution, "1m"):
        raise ValueError(f"Incomplete 1m execution data: expected {expected_minutes}, received {len(execution)}")
    if report_gaps(five, "5m"):
        raise ValueError("Incomplete 5m analysis data")
    models = [selected_model] if selected_model else cfg["backtest"].get("execution_models", ["high_first", "low_first", "conservative"])
    candidates = cfg.get("research", {}).get("monthly_candidates", {})
    scenarios = [("baseline", {})]
    if instrument in candidates:
        scenarios.append(("january_candidate", candidates[instrument]))
    monthly_rows, overall_rows = [], []
    for scenario, overrides in scenarios:
        scenario_cfg = deepcopy(run_cfg)
        scenario_cfg["grid"].update(overrides)
        timeframe = scenario_cfg["grid"].get("analysis_timeframe", "5m")
        analysis = _analysis_bars(one, timeframe, five)
        analysis = analysis[analysis.timestamp < boundaries[-1]].copy()
        for mode in models:
            engine = Backtester(scenario_cfg, spec, mode)
            result = engine.run(analysis, execution, funding)
            overall_rows.append({"instrument": instrument, "scenario": scenario, "execution_model": mode, **{k: v for k, v in result.items() if k not in {"trades", "cycles", "equity"}}})
            equity = pd.DataFrame(result["equity"])
            equity["timestamp"] = pd.to_datetime(equity.timestamp, utc=True)
            trades = pd.DataFrame(result["trades"])
            if not trades.empty:
                trades["entry_time"] = pd.to_datetime(trades.entry_time, utc=True)
                trades["exit_time"] = pd.to_datetime(trades.exit_time, utc=True)
            cycles = pd.DataFrame(result["cycles"])
            if not cycles.empty:
                cycles["start_time"] = pd.to_datetime(cycles.start_time, utc=True)
                cycles["end_time"] = pd.to_datetime(cycles.end_time, utc=True)
            funding_ledger = pd.DataFrame(engine.funding_ledger)
            previous_equity = float(result["initial_capital"])
            for month_start, month_end in zip(boundaries[:-1], boundaries[1:]):
                month_equity = equity[(equity.timestamp >= month_start) & (equity.timestamp < month_end)]
                if month_equity.empty:
                    raise ValueError(f"Missing execution data for {month_start.strftime('%Y-%m')}")
                ending_equity = float(month_equity.equity.iloc[-1])
                closed = trades[(trades.exit_time >= month_start) & (trades.exit_time < month_end)] if not trades.empty else trades
                opened = trades[(trades.entry_time >= month_start) & (trades.entry_time < month_end)] if not trades.empty else trades
                fee_total = float(opened.entry_fee.sum() + closed.exit_fee.sum()) if not trades.empty else 0.0
                funding_total = float(funding_ledger.loc[(funding_ledger.timestamp >= month_start) & (funding_ledger.timestamp < month_end), "amount"].sum()) if not funding_ledger.empty else 0.0
                grid_closed = closed[closed.exit_type == "grid"] if not closed.empty else closed
                forced_closed = closed[closed.exit_type == "breakout"] if not closed.empty else closed
                ended = cycles[(cycles.end_time >= month_start) & (cycles.end_time < month_end)] if not cycles.empty else cycles
                durations = (ended.end_time - ended.start_time).dt.total_seconds() / 3600 if not ended.empty else pd.Series(dtype=float)
                breakout_ids = ended.loc[ended.exit_reason.isin(["upper", "lower"]), "cycle_id"] if not ended.empty else pd.Series(dtype=int)
                winning_prior = trades[(trades.cycle_id.isin(breakout_ids)) & (trades.exit_type == "grid") & (trades.net_pnl > 0)].groupby("cycle_id").size() if not trades.empty else pd.Series(dtype=int)
                avg_wins_before_breakout = float(winning_prior.reindex(breakout_ids, fill_value=0).mean()) if len(breakout_ids) else 0.0
                monthly_rows.append({"instrument": instrument, "month": month_start.strftime("%Y-%m"), "scenario": scenario, "execution_model": mode, "equity_start": previous_equity, "equity_end": ending_equity, "net_pnl": ending_equity - previous_equity, "return_pct": (ending_equity / previous_equity - 1) * 100, "grid_closed_pnl": float(grid_closed.net_pnl.sum()) if not grid_closed.empty else 0.0, "breakout_closed_pnl": float(forced_closed.net_pnl.sum()) if not forced_closed.empty else 0.0, "breakout_loss_total": float(forced_closed.loc[forced_closed.net_pnl < 0, "net_pnl"].sum()) if not forced_closed.empty else 0.0, "fees_total": fee_total, "funding_total": funding_total, "avg_cycle_hours": float(durations.mean()) if not durations.empty else 0.0, "avg_profitable_grid_trades_before_breakout": avg_wins_before_breakout, "win_rate_cycles_pct": float((ended.pnl > 0).mean() * 100) if not ended.empty else 0.0, "trade_count": len(closed), "cycle_count": len(ended)})
                previous_equity = ending_equity
            print(f"Compound {instrument}: {scenario} {mode} complete", flush=True)
    out = Path(cfg["data"]["results_dir"]) / instrument
    out.mkdir(parents=True, exist_ok=True)
    stem = f"compound_{boundaries[0].strftime('%Y-%m')}_to_{boundaries[-2].strftime('%Y-%m')}"
    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(out / f"{stem}_monthly.csv", index=False)
    monthly_metrics = ["equity_start", "equity_end", "net_pnl", "return_pct", "grid_closed_pnl", "breakout_closed_pnl", "breakout_loss_total", "fees_total", "funding_total", "avg_cycle_hours", "avg_profitable_grid_trades_before_breakout", "win_rate_cycles_pct", "trade_count", "cycle_count"]
    monthly_summary = monthly.groupby(["instrument", "month", "scenario"])[monthly_metrics].agg(["mean", "min", "max"])
    monthly_summary.columns = [f"{metric}_{stat}" for metric, stat in monthly_summary.columns]
    monthly_summary.reset_index().to_csv(out / f"{stem}_monthly_summary.csv", index=False)
    pd.DataFrame(overall_rows).to_csv(out / f"{stem}_overall.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OKX neutral-grid historical backtester")
    parser.add_argument("command", nargs="?", choices=["download", "run", "study", "monthly", "compound", "chart", "trade-backtest", "holding-study", "risk-study", "compare", "discover", "serve", "test"], default="run")
    parser.add_argument("--config")
    parser.add_argument("--discovery-mode", choices=["one_at_a_time", "combinations", "matrix"], default="one_at_a_time")
    parser.add_argument("--discovery-factors", nargs="+", choices=[
        "deviation", "depth", "max_structure_violations", "max_channel_slope_ratio", "stability_lambda"])
    parser.add_argument("--max-breakout-pending-bars", type=int)
    parser.add_argument("--instrument", help="Override configured instrument")
    parser.add_argument("--model", choices=["high_first", "low_first", "conservative"])
    parser.add_argument("--factor", choices=["lookback_hours", "grid_count", "boundary_extension_pct", "cooldown_minutes", "analysis_timeframe"])
    parser.add_argument("--months", type=int, default=3)
    parser.add_argument("--timeframe")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--deviation-mode", choices=["ATR", "percent"])
    parser.add_argument("--deviation", type=float)
    parser.add_argument("--atr-period", type=int)
    parser.add_argument("--min-bars-between-pivots", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--min-high-pivots", type=int)
    parser.add_argument("--min-low-pivots", type=int)
    parser.add_argument("--forming-min-high-pivots", type=int)
    parser.add_argument("--forming-min-low-pivots", type=int)
    parser.add_argument("--confirmed-min-high-pivots", type=int)
    parser.add_argument("--confirmed-min-low-pivots", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--regression-mode", choices=["WLS", "STABLE_WLS"])
    parser.add_argument("--stability-lambda", type=float)
    parser.add_argument("--stability-anchor-count", type=int)
    parser.add_argument("--stability-anchor-weight-start", type=float)
    parser.add_argument("--stability-anchor-weight-end", type=float)
    parser.add_argument("--max-origin-shift-atr", type=float)
    parser.add_argument("--max-historical-shift-atr", type=float)
    parser.add_argument("--max-slope-change-atr", type=float)
    parser.add_argument("--geometry-horizon-bars", type=int)
    parser.add_argument("--min-channel-width-atr", type=float)
    parser.add_argument("--max-channel-slope-ratio", type=float)
    parser.add_argument("--breakout-confirmation-bars", type=int)
    parser.add_argument("--breakout-distance-atr", type=float)
    parser.add_argument("--no-freeze-channel-during-breakout", action="store_true")
    parser.add_argument("--disable-geometry-constraints", action="store_true")
    parser.add_argument("--zone-mode", choices=["ATR", "RESIDUAL", "HYBRID"])
    parser.add_argument("--zone-atr-multiplier", type=float)
    parser.add_argument("--residual-metric", choices=["MAE", "MEDIAN_ABS", "RMSE"])
    parser.add_argument("--residual-scale", type=float)
    parser.add_argument("--touch-mode", choices=["wick_touch", "close_touch"])
    parser.add_argument("--touch-atr-tolerance", type=float)
    parser.add_argument("--breakout-atr-tolerance", type=float)
    parser.add_argument("--evaluation-horizon", type=int)
    parser.add_argument("--max-structure-violations", type=int)
    parser.add_argument("--equal-pivot-atr-tolerance", type=float)
    parser.add_argument("--max-lookback-bars", type=int)
    parser.add_argument("--build-period-candles", type=int)
    parser.add_argument("--channel-view", choices=["CURRENT", "HISTORICAL", "ALL_CHANNELS"])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.command == "test":
        import pytest
        return int(pytest.main(["-q", "tests"]))
    if args.command in ("chart", "trade-backtest", "holding-study", "risk-study", "compare", "discover", "serve"):
        from .charting import create_chart, load_chart_config, validate_chart_config
        cfg = load_chart_config(args.config or "configs/chart.yaml")
        for field, value in (("instrument", args.instrument), ("timeframe", args.timeframe), ("start_date", args.start_date), ("end_date", args.end_date)):
            if value is not None:
                cfg["data"][field] = value
        for field in ("deviation_mode", "deviation", "atr_period", "min_bars_between_pivots", "depth"):
            value = getattr(args, field)
            if value is not None:
                cfg["zigzag"][field] = value
        for field in ("forming_min_high_pivots", "forming_min_low_pivots", "confirmed_min_high_pivots", "confirmed_min_low_pivots", "regression_mode", "weight_decay", "stability_lambda", "stability_anchor_count", "stability_anchor_weight_start", "stability_anchor_weight_end", "max_origin_shift_atr", "max_historical_shift_atr", "max_slope_change_atr", "geometry_horizon_bars", "min_channel_width_atr", "max_channel_slope_ratio", "breakout_confirmation_bars", "breakout_distance_atr", "zone_mode", "zone_atr_multiplier", "residual_metric", "residual_scale", "touch_mode", "touch_atr_tolerance", "breakout_atr_tolerance", "evaluation_horizon", "max_structure_violations", "equal_pivot_atr_tolerance", "max_lookback_bars", "build_period_candles"):
            value = getattr(args, field)
            if value is not None:
                cfg["channel"][field] = value
        if args.disable_geometry_constraints:
            cfg["channel"]["enable_geometry_constraints"] = False
        if args.no_freeze_channel_during_breakout:
            cfg["channel"]["freeze_channel_during_breakout"] = False
        for old, new in (("min_high_pivots", "confirmed_min_high_pivots"), ("min_low_pivots", "confirmed_min_low_pivots")):
            value = getattr(args, old)
            if value is not None:
                cfg["channel"][new] = value
        if args.channel_view is not None:
            cfg["channel"]["view_mode"] = args.channel_view
        if args.max_breakout_pending_bars is not None:
            cfg["channel"]["max_breakout_pending_bars"] = args.max_breakout_pending_bars
        if args.command == "holding-study":
            cfg["trade_backtest"]["backtest_enabled"] = True
            cfg["trade_backtest"]["holding_study_enabled"] = True
        if args.command == "risk-study":
            cfg["trade_backtest"].update(backtest_enabled=True, max_holding_bars=72,
                                         leverage=3.0, position_sizing_mode="FIXED_RISK",
                                         holding_study_enabled=False)
        validate_chart_config(cfg)
        if args.command in ("chart", "trade-backtest", "holding-study", "risk-study"):
            result = create_chart(cfg)
            if args.command == "chart":
                print(json.dumps(result, indent=2, ensure_ascii=False))
            elif args.command == "holding-study":
                print(json.dumps(result["holding_research"], indent=2, ensure_ascii=False))
            elif args.command == "risk-study":
                import yaml
                from .risk_research import run_risk_research
                folder = Path(result["chart_png"]).parent
                actual = yaml.safe_load((folder / "trade_backtest" / "backtest_config.yaml").read_text(encoding="utf-8"))
                candles = pd.read_csv(result["data_csv"], parse_dates=["timestamp"])
                signals = json.loads(Path(result["signals_json"]).read_text(encoding="utf-8"))
                funding = (pd.read_csv(actual["funding_csv"], parse_dates=["timestamp"])
                           if actual["enable_funding"] and actual.get("funding_csv") else None)
                research = run_risk_research(candles, signals, actual, funding=funding,
                                             spec=actual.get("instrument_spec"),
                                             calculation_end=result["used_candles"],
                                             output=folder / "risk_research")
                if actual["risk_per_trade"] == 0.01:
                    previous = json.loads((folder / "trade_backtest" / "opposite_zone" / "trades.json")
                                          .read_text(encoding="utf-8"))
                    if previous != research["runs"]["1%"]["trades"]:
                        raise RuntimeError("1% risk study differs from the original 72-bar backtest")
                print(json.dumps({"comparison": research["comparison"],
                                  "directory": research["directory"]}, indent=2, ensure_ascii=False))
            else:
                print(json.dumps({"backtest": result["trade_backtest"], "chart_png": result["chart_png"]},
                                 indent=2, ensure_ascii=False))
        elif args.command == "discover":
            from .charting import download_chart_data
            from .channel_discovery import research_channels
            frame, _ = download_chart_data(cfg)
            out = Path(cfg["data"]["results_dir"]) / "discovery" / args.discovery_mode
            result = research_channels(frame, cfg, out, args.discovery_mode, args.discovery_factors)
            print(json.dumps({"csv": str(out / "parameter_comparison.csv"), "configurations": len(result)}, ensure_ascii=False))
        elif args.command == "compare":
            from .charting import download_chart_data
            from .channel_comparison import compare_channels
            frame, _ = download_chart_data(cfg)
            path = Path(cfg["data"]["results_dir"]) / "charts" / "parameter_comparison.csv"
            comparison = compare_channels(frame, cfg, path)
            print(json.dumps({"csv": str(path), "configurations": len(comparison), "top": comparison.head(10).to_dict("records")}, ensure_ascii=False, indent=2))
        else:
            from .web import create_app
            create_app(cfg).run(host=args.host, port=args.port, debug=False)
        return 0
    cfg = load_config(args.config or "configs/default.yaml"); instrument = args.instrument or cfg["data"]["instrument"]
    if args.command == "download": cmd_download(cfg, instrument)
    elif args.command == "study": cmd_study(cfg, instrument, args.model, args.factor)
    elif args.command == "monthly": cmd_monthly(cfg, instrument, args.months, args.model)
    elif args.command == "compound": cmd_compound(cfg, instrument, args.months, args.model)
    else: cmd_run(cfg, instrument, args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
