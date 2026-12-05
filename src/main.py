from __future__ import annotations

import argparse
from datetime import timedelta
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
    mins = int(cfg["grid"]["lookback_candles"]) * 5 + 5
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
    cache = Path(cfg["data"]["cache_dir"]); spec_file = cache / f"{instrument}_spec.json"
    if spec_file.exists():
        from .models import InstrumentSpec
        spec = InstrumentSpec(**json.loads(spec_file.read_text(encoding="utf-8")))
    else:
        spec = fetch_instrument(instrument); cache.mkdir(parents=True, exist_ok=True); spec_file.write_text(json.dumps(spec.__dict__, indent=2), encoding="utf-8")
    start = pd.Timestamp(cfg["data"]["start_date"], tz="UTC"); end = pd.Timestamp(cfg["data"]["end_date"], tz="UTC")
    five = five[(five.timestamp >= start) & (five.timestamp < end)].copy()
    one = one[(one.timestamp >= start) & (one.timestamp < end)].copy()
    models = [selected_model] if selected_model else cfg["backtest"].get("execution_models", ["high_first", "low_first", "conservative"])
    outputs = []
    for mode in models:
        engine = Backtester(cfg, spec, mode)
        result = engine.run(five, one, funding)
        out = Path(cfg["data"]["results_dir"]) / instrument / mode
        write_report(result, out, cfg, five, mode)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OKX neutral-grid historical backtester")
    parser.add_argument("command", nargs="?", choices=["download", "run", "test"], default="run")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--instrument", help="Override configured instrument")
    parser.add_argument("--model", choices=["high_first", "low_first", "conservative"])
    args = parser.parse_args(argv)
    if args.command == "test":
        import pytest
        return int(pytest.main(["-q", "tests"]))
    cfg = load_config(args.config); instrument = args.instrument or cfg["data"]["instrument"]
    if args.command == "download": cmd_download(cfg, instrument)
    else: cmd_run(cfg, instrument, args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
