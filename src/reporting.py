from __future__ import annotations

import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _json_safe(value):
    if isinstance(value, dict): return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list): return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def write_report(result: dict, output: str | Path, config: dict, five: pd.DataFrame, mode: str) -> None:
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    serial = {k: v for k, v in result.items() if k not in {"trades", "cycles", "equity"}}
    serial["execution_model"] = mode
    (out / "summary.json").write_text(json.dumps(_json_safe(serial), indent=2, allow_nan=False, default=str), encoding="utf-8")
    (out / "config_used.yaml").write_text(__import__("yaml").safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    pd.DataFrame(result["trades"]).to_csv(out / "trades.csv", index=False)
    pd.DataFrame(result["cycles"]).to_csv(out / "grid_cycles.csv", index=False)
    eq = pd.DataFrame(result["equity"])
    eq.to_csv(out / "equity.csv", index=False)
    if not eq.empty:
        fig, ax = plt.subplots(figsize=(12, 5)); ax.plot(pd.to_datetime(eq.timestamp), eq.equity); ax.set(title="Equity Curve", ylabel="USDT"); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out / "equity_curve.png", dpi=140); plt.close(fig)
        if "drawdown" not in eq: eq["drawdown"] = eq.equity / eq.equity.cummax() - 1
        fig, ax = plt.subplots(figsize=(12, 4)); ax.fill_between(pd.to_datetime(eq.timestamp), eq.drawdown * 100, 0, alpha=.5); ax.set(title="Drawdown", ylabel="%", xlabel="UTC"); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out / "drawdown.png", dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(12, 4)); ax.plot(pd.to_datetime(eq.timestamp), eq.equity - float(result["initial_capital"])); ax.set(title="Cumulative PnL", ylabel="USDT"); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out / "cumulative_pnl.png", dpi=140); plt.close(fig)
    if not five.empty:
        fig, ax = plt.subplots(figsize=(14, 6)); x = pd.to_datetime(five.timestamp); ax.plot(x, five.close, lw=.7, label="Close")
        cycles = pd.DataFrame(result["cycles"])
        for row in cycles.itertuples():
            end_time = pd.to_datetime(row.end_time) if pd.notna(row.end_time) else x.iloc[-1]
            levels = __import__("numpy").linspace(row.lower, row.upper, int(config["grid"]["grid_count"]) + 1)
            for i, level in enumerate(levels):
                ax.hlines(level, pd.to_datetime(row.start_time), end_time, colors="tab:blue" if i in (0, len(levels) - 1) else "gray", alpha=.3 if i in (0, len(levels) - 1) else .12, lw=.7)
        trades = pd.DataFrame(result["trades"])
        if not trades.empty:
            ax.scatter(pd.to_datetime(trades.entry_time), trades.entry_price, marker="^", s=12, label="Entry")
            ax.scatter(pd.to_datetime(trades.exit_time), trades.exit_price, marker="v", s=12, label="Exit")
        ax.set(title="Price, cycle bounds, and fills", ylabel="Price"); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out / "price_grid_trades.png", dpi=140); plt.close(fig)
    cycles = pd.DataFrame(result["cycles"])
    fig, ax = plt.subplots(figsize=(9, 4))
    if not cycles.empty: ax.hist(cycles.pnl, bins=min(30, max(5, len(cycles))), edgecolor="white")
    ax.set(title="Trading cycle return distribution", xlabel="Cycle PnL (USDT)", ylabel="Cycles"); fig.tight_layout(); fig.savefig(out / "cycle_returns.png", dpi=140); plt.close(fig)
