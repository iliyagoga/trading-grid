"""One-factor study of fixed risk per trade on the existing channel signals."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .trade_backtest import simulate_trades, validate_trade_config


RISK_LEVELS = (0.01, 0.02, 0.03, 0.04, 0.05)


def run_risk_research(frame: pd.DataFrame, signals: list[dict], config: dict, *,
                      funding: pd.DataFrame | None = None, spec: dict | None = None,
                      calculation_end: int | None = None, output: str | Path | None = None) -> dict:
    """Keep every parameter fixed except risk_per_trade; use independent equity for each run."""
    cfg = validate_trade_config(config)
    base = validate_trade_config({**cfg, "max_holding_bars": 72, "leverage": 3.,
                                  "position_sizing_mode": "FIXED_RISK", "tp_mode": "OPPOSITE_ZONE",
                                  "enable_break_even": False, "enable_trailing_stop": False,
                                  "enable_partial_close": False, "enable_health_exit": False,
                                  "enable_channel_completed_exit": False,
                                  "enable_channel_breakout_exit": False})
    end = min(calculation_end or len(frame), len(frame))
    if end < 1:
        raise ValueError("risk study requires at least one candle")
    frame = frame.iloc[:end].reset_index(drop=True)
    relevant = [signal for signal in signals if int(signal["signal_index"]) < end]
    runs = {}
    rows = []
    for level in RISK_LEVELS:
        variant = {**base, "risk_per_trade": level}
        run = simulate_trades(frame, relevant, variant, "OPPOSITE_ZONE",
                              funding=funding, spec=spec, calculation_end=end)
        label = f"{level * 100:.0f}%"
        runs[label] = run
        stats = run["summary"]
        trades = run["trades"]
        effective = [100 * trade["initial_risk"] / trade["equity_before"] for trade in trades]
        cap_bound = 0
        for trade in trades:
            expected_loss_per_unit = trade["initial_risk"] / trade["quantity"]
            desired_quantity = trade["equity_before"] * level / expected_loss_per_unit
            affordable_quantity = (trade["equity_before"] * base["max_margin_fraction"] /
                                   (trade["entry_price"] / base["leverage"] +
                                    trade["entry_price"] * base["entry_fee_rate"]))
            cap_bound += desired_quantity > affordable_quantity + 1e-9
        rows.append({"risk_per_trade_pct": 100 * level, "initial_capital": stats["initial_capital"],
                     "final_capital": stats["final_capital"], "net_profit": stats["net_profit"],
                     "net_profit_pct": stats["net_profit_pct"],
                     "max_drawdown_pct": stats["max_drawdown_pct"],
                     "return_to_drawdown": stats["net_profit_pct"] / abs(stats["max_drawdown_pct"])
                     if stats["max_drawdown_pct"] else None,
                     "opened_trades": stats["opened_trades"], "win_rate_pct": stats["win_rate_pct"],
                     "profit_factor": stats["profit_factor"],
                     "expectancy_usdt": stats["expectancy_usdt"], "expectancy_r": stats["expectancy_r"],
                     "average_effective_initial_risk_pct": float(np.mean(effective)) if effective else None,
                     "max_effective_initial_risk_pct": max(effective) if effective else None,
                     "margin_cap_bound_trades": cap_bound,
                     "largest_realized_loss_pct_equity": min((trade["pnl_pct_equity"] for trade in trades),
                                                             default=None),
                     "total_trading_cost": stats["total_trading_cost"],
                     "skipped_signals": stats["skipped_signals"],
                     "skipped_position_open": stats["skip_reasons"].get("POSITION_ALREADY_OPEN", 0),
                     "time_in_position_pct": stats["time_in_position_pct"],
                     "exit_stop_loss": stats["exit_reasons"].get("STOP_LOSS", 0),
                     "exit_take_profit": stats["exit_reasons"].get("TAKE_PROFIT", 0),
                     "exit_timeout": stats["exit_reasons"].get("TIMEOUT", 0),
                     "exit_end_of_data": stats["exit_reasons"].get("END_OF_DATA", 0),
                     "funding_status": stats["funding_status"],
                     "liquidation_model": stats["liquidation_model"]})
    all_ids = sorted({str(trade["signal_id"]) for run in runs.values() for trade in run["trades"]})
    by_label = {label: {str(trade["signal_id"]): trade for trade in run["trades"]}
                for label, run in runs.items()}
    trade_rows = [{"signal_id": sid,
                   **{f"{label}_{field}": by_label[label].get(sid, {}).get(field)
                      for label in runs for field in ("entry_time", "exit_time", "exit_reason",
                                                     "quantity", "initial_risk", "margin",
                                                     "equity_before", "net_pnl", "realized_r")}}
                  for sid in all_ids]
    curves = pd.DataFrame({"index": range(end), "time": frame.timestamp.astype(str),
                           **{f"equity_{label}": run["equity_curve"].equity for label, run in runs.items()},
                           **{f"drawdown_{label}": run["equity_curve"].drawdown_pct for label, run in runs.items()}})
    result = {"comparison": rows, "trade_comparison": trade_rows, "runs": runs}
    if output is not None:
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "risk_comparison.csv", index=False)
        (out / "risk_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        pd.DataFrame(trade_rows).to_csv(out / "risk_trade_comparison.csv", index=False)
        curves.to_csv(out / "risk_equity_curves.csv", index=False)
        (out / "risk_config.yaml").write_text(yaml.safe_dump(
            {**base, "risk_per_trade_levels": list(RISK_LEVELS), "instrument_spec": spec},
            sort_keys=False, allow_unicode=True), encoding="utf-8")
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        for label, run in runs.items():
            curve = run["equity_curve"]
            axes[0, 0].plot(curve["index"], curve["equity"], label=label)
            axes[0, 1].plot(curve["index"], curve["drawdown_pct"], label=label)
        labels = list(runs)
        axes[1, 0].bar(labels, [row["net_profit_pct"] for row in rows])
        axes[1, 1].bar(labels, [row["average_effective_initial_risk_pct"] or 0 for row in rows])
        for ax, title in zip(axes.flat, ("Equity (USDT)", "Drawdown (%)", "Net return (%)",
                                         "Actual initial risk per trade (%)")):
            ax.set_title(title)
            ax.grid(alpha=.2)
        axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(out / "risk_comparison.png", dpi=140)
        plt.close(fig)
        result["directory"] = str(out)
    return result
