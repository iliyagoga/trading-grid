"""Independent holding-period runs and counterfactual follow-up of 72-bar timeouts."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .trade_backtest import _slippage, _tick_price, simulate_trades, validate_trade_config


def _label(period: int | None) -> str:
    return "UNLIMITED" if period is None else str(period)


def _move_metrics(frame: pd.DataFrame, trade: dict) -> dict:
    """Use completed holding bars; on the exit bar only the executed exit is known."""
    sign = 1 if trade["side"] == "LONG" else -1
    entry = trade["entry_price"]
    best, worst, best_index = 0., 0., trade["entry_index"]
    for i in range(trade["entry_index"], trade["exit_index"]):
        bar = frame.iloc[i]
        favorable = sign * (float(bar.high if sign == 1 else bar.low) - entry)
        adverse = -sign * (float(bar.low if sign == 1 else bar.high) - entry)
        if favorable > best:
            best, best_index = favorable, i
        worst = max(worst, adverse)
    exit_favorable = sign * (trade["exit_price"] - entry)
    if exit_favorable > best:
        best, best_index = exit_favorable, trade["exit_index"]
    worst = max(worst, -exit_favorable)
    gross = trade["gross_pnl"]
    best_profit = best * trade["quantity"]
    return {"mfe_time": str(frame.timestamp.iloc[best_index]) if best > 0 else None,
            "max_favorable_r": best_profit / trade["initial_risk"] if trade["initial_risk"] else None,
            "profit_capture_ratio": gross / best_profit if best_profit > 0 else None,
            "uncaptured_gross_profit": best_profit - gross,
            "mfe_pct": 100 * best / entry, "mae_pct": 100 * worst / entry,
            "realized_r": trade["realized_r"]}


def _follow_timeout(frame: pd.DataFrame, trade: dict, cfg: dict,
                    period: int | None, spec: dict | None,
                    funding_rates: dict[pd.Timestamp, float]) -> dict:
    """Standalone hypothetical continuation, never added to strategy equity."""
    sign = 1 if trade["side"] == "LONG" else -1
    entry = trade["entry_price"]
    stop, tp = trade["stop_loss"], trade["take_profit"]
    quantity = trade["quantity"]
    last = len(frame) - 1 if period is None else min(len(frame) - 1, trade["entry_index"] + period - 1)
    if last <= trade["exit_index"]:
        return {"exit_index": trade["exit_index"], "exit_time": trade["exit_time"],
                "exit_price": trade["exit_price"], "exit_reason": "END_OF_DATA",
                "net_pnl": trade["net_pnl"], "additional_holding_bars": 0,
                "mfe_after_timeout_pct": 0., "mae_after_timeout_pct": 0.,
                "max_potential_profit_after_timeout": 0., "first_level_reached": None,
                "tp_touched": False, "sl_touched": False,
                "intrabar_conflict": False, "evaluation_complete": False}
    best, worst = 0., 0.
    funding = trade["funding_pnl"]
    if cfg["enable_funding"] and last > trade["exit_index"]:
        timeout_bar = frame.iloc[trade["exit_index"]]
        rate = funding_rates.get(pd.Timestamp(timeout_bar.timestamp))
        if rate is not None:
            funding -= sign * quantity * float(timeout_bar.close) * rate
    first_level = None
    reason = "END_OF_DATA" if period is None or last == len(frame) - 1 else "TIMEOUT"
    exit_index, raw, price = last, float(frame.close.iloc[last]), None
    conflict = False
    tp_touched = sl_touched = False
    for i in range(trade["exit_index"] + 1, last + 1):
        bar = frame.iloc[i]
        hit_sl = float(bar.low) <= stop if sign == 1 else float(bar.high) >= stop
        hit_tp = float(bar.high) >= tp if sign == 1 else float(bar.low) <= tp
        if hit_sl or hit_tp:
            conflict = hit_sl and hit_tp
            tp_touched, sl_touched = hit_tp, hit_sl
            reason = "STOP_LOSS" if hit_sl else "TAKE_PROFIT"
            raw = float(bar.open) if hit_sl and ((sign == 1 and bar.open <= stop) or
                                                  (sign == -1 and bar.open >= stop)) else stop if hit_sl else tp
            price = (_tick_price(_slippage(raw, trade["side"], False, cfg["slippage_bps"]),
                                 trade["side"], False, spec) if hit_sl else tp)
            first_level = reason
            exit_index = i
            break
        favorable = sign * (float(bar.high if sign == 1 else bar.low) - entry)
        adverse = -sign * (float(bar.low if sign == 1 else bar.high) - entry)
        best, worst = max(best, favorable), max(worst, adverse)
        if cfg["enable_funding"]:
            rate = funding_rates.get(pd.Timestamp(bar.timestamp))
            if rate is not None:
                funding -= sign * quantity * float(bar.close) * rate
    if price is None:
        price = _tick_price(_slippage(raw, trade["side"], False, cfg["slippage_bps"]),
                            trade["side"], False, spec)
    final_move = sign * (price - entry)
    best, worst = max(best, final_move), max(worst, -final_move)
    gross = final_move * quantity
    exit_fee = abs(price * quantity) * cfg["exit_fee_rate"]
    net = gross - trade["entry_fee"] - exit_fee + funding
    return {"exit_index": exit_index, "exit_time": str(frame.timestamp.iloc[exit_index]),
            "exit_price": price, "exit_reason": reason, "net_pnl": net,
            "additional_holding_bars": exit_index - trade["exit_index"],
            "mfe_after_timeout_pct": 100 * best / entry,
            "mae_after_timeout_pct": 100 * worst / entry,
            "max_potential_profit_after_timeout": best * quantity,
            "first_level_reached": first_level, "intrabar_conflict": conflict,
            "tp_touched": tp_touched, "sl_touched": sl_touched,
            "evaluation_complete": reason in ("STOP_LOSS", "TAKE_PROFIT") or
            (period is not None and exit_index < len(frame) - 1)}


def timeout_analysis(frame: pd.DataFrame, baseline: dict, cfg: dict, spec: dict | None,
                     funding: pd.DataFrame | None = None) -> list[dict]:
    rates = {} if funding is None else {pd.Timestamp(row.timestamp): float(row.fundingRate)
                                        for row in funding.itertuples(index=False)}
    rows = []
    for trade in baseline["trades"]:
        if trade["exit_reason"] != "TIMEOUT":
            continue
        after = {period: _follow_timeout(frame, trade, cfg, period, spec, rates)
                 for period in cfg["holding_periods"] if period is None or period > 72}
        unlimited = after.get(None) or _follow_timeout(frame, trade, cfg, None, spec, rates)
        actual = _move_metrics(frame, trade)
        row = {"signal_id": trade["signal_id"], "side": trade["side"],
               "entry_time": trade["entry_time"], "entry_price": trade["entry_price"],
               "stop_loss": trade["stop_loss"], "take_profit": trade["take_profit"],
               "original_exit_time": trade["exit_time"], "original_exit_price": trade["exit_price"],
               "original_net_pnl": trade["net_pnl"],
               "extended_exit_time": unlimited["exit_time"], "extended_exit_price": unlimited["exit_price"],
               "extended_exit_reason": unlimited["exit_reason"], "extended_net_pnl": unlimited["net_pnl"],
               "additional_pnl": unlimited["net_pnl"] - trade["net_pnl"],
               "additional_holding_bars": unlimited["additional_holding_bars"],
               "mfe_before_timeout_pct": actual["mfe_pct"],
               "mfe_after_timeout_pct": unlimited["mfe_after_timeout_pct"],
               "mae_after_timeout_pct": unlimited["mae_after_timeout_pct"],
               "max_potential_profit_after_timeout": unlimited["max_potential_profit_after_timeout"],
               "original_tp_reached": unlimited["tp_touched"],
               "original_sl_reached": unlimited["sl_touched"],
               "first_level_reached": unlimited["first_level_reached"],
               "intrabar_conflict": unlimited["intrabar_conflict"],
               "evaluation_complete": unlimited["evaluation_complete"]}
        for period in cfg["holding_periods"]:
            if period == 72:
                row["result_72_net_pnl"] = trade["net_pnl"]
                row["result_72_reason"] = "TIMEOUT"
            else:
                outcome = after.get(period)
                if outcome is not None:
                    row[f"result_{_label(period)}_net_pnl"] = outcome["net_pnl"]
                    row[f"result_{_label(period)}_reason"] = outcome["exit_reason"]
        rows.append(row)
    return rows


def _comparison_row(period: int | None, run: dict, source_signals: int,
                    movement: list[dict]) -> dict:
    stats = run["summary"]
    durations = [trade["holding_bars"] for trade in run["trades"]]
    def mean(field):
        values = [item[field] for item in movement if item[field] is not None]
        return float(np.mean(values)) if values else None
    dd = abs(stats["max_drawdown_pct"])
    return {"holding_period": _label(period), "source_signals": source_signals,
            "opened_trades": stats["opened_trades"], "closed_trades": stats["closed_trades"],
            "final_capital": stats["final_capital"], "net_profit": stats["net_profit"],
            "net_profit_pct": stats["net_profit_pct"], "win_rate_pct": stats["win_rate_pct"],
            "profit_factor": stats["profit_factor"], "expectancy_usdt": stats["expectancy_usdt"],
            "expectancy_r": stats["expectancy_r"], "max_drawdown_pct": stats["max_drawdown_pct"],
            "return_to_drawdown": stats["net_profit_pct"] / dd if dd else None,
            "average_win": stats["average_win"], "average_loss": stats["average_loss"],
            "average_holding_bars": stats["average_holding_bars"],
            "median_holding_bars": float(np.median(durations)) if durations else None,
            "max_holding_bars_observed": max(durations) if durations else None,
            **{f"exit_{name}": stats["exit_reasons"].get(name, 0)
               for name in ("STOP_LOSS", "TAKE_PROFIT", "TIMEOUT", "END_OF_DATA")},
            "skipped_signals": stats["skipped_signals"],
            "skipped_position_open": stats["skip_reasons"].get("POSITION_ALREADY_OPEN", 0),
            "average_mfe_pct": mean("mfe_pct"), "average_mae_pct": mean("mae_pct"),
            "average_profit_capture_ratio": mean("profit_capture_ratio"),
            "profitable_to_loss_count": sum(item["mfe_pct"] > 0 and item["realized_r"] < 0 for item in movement),
            "time_in_position_pct": stats["time_in_position_pct"],
            "total_trading_cost": stats["total_trading_cost"],
            "funding_status": stats["funding_status"],
            "liquidation_model": stats["liquidation_model"],
            "by_side": stats["by_side"]}


def _plots(out: Path, runs: dict, comparison: list[dict]) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(16, 15))
    for label, run in runs.items():
        curve = run["equity_curve"]
        axes[0, 0].plot(curve["index"], curve["equity"], label=label)
        axes[0, 1].plot(curve["index"], curve["drawdown_pct"], label=label)
    labels = [row["holding_period"] for row in comparison]
    axes[1, 0].bar(labels, [row["net_profit_pct"] for row in comparison])
    axes[1, 1].bar(labels, [row["profit_factor"] or 0 for row in comparison])
    axes[2, 0].hist([[t["holding_bars"] for t in run["trades"]] for run in runs.values()],
                    bins=20, label=list(runs), histtype="step")
    reasons = ("STOP_LOSS", "TAKE_PROFIT", "TIMEOUT", "END_OF_DATA")
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for reason in reasons:
        values = np.array([row[f"exit_{reason}"] for row in comparison])
        axes[2, 1].bar(x, values, bottom=bottom, label=reason)
        bottom += values
    axes[2, 1].set_xticks(x, labels)
    axes[3, 0].bar(labels, [row["skipped_position_open"] for row in comparison])
    axes[3, 1].axis("off")
    for ax, title in zip(axes.flat, ("Equity (USDT)", "Drawdown (%)", "Net return (%)",
                                    "Profit factor", "Holding duration (bars)", "Exit reasons",
                                    "Signals skipped by open position", "")):
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    axes[2, 0].legend()
    axes[2, 1].legend()
    fig.tight_layout()
    fig.savefig(out / "holding_period_charts.png", dpi=140)
    plt.close(fig)


def run_holding_research(frame: pd.DataFrame, signals: list[dict], config: dict, *,
                         history=None, health=None, funding=None, spec=None,
                         calculation_end: int | None = None, output: str | Path | None = None) -> dict:
    cfg = validate_trade_config(config)
    if not cfg["holding_study_enabled"] or not cfg["backtest_enabled"]:
        return {"enabled": False}
    end = min(calculation_end or len(frame), len(frame))
    if end < 1:
        raise ValueError("holding study requires at least one candle")
    frame = frame.iloc[:end].reset_index(drop=True)
    relevant = [signal for signal in signals if int(signal["signal_index"]) < end]
    runs = {}
    for period in cfg["holding_periods"]:
        variant = {**cfg, "max_holding_bars": period}
        runs[_label(period)] = simulate_trades(frame, relevant, variant, "OPPOSITE_ZONE",
                                                history=history, health=health, funding=funding,
                                                spec=spec, calculation_end=end)
    baseline = runs["72"]
    movements = {label: [_move_metrics(frame, trade) for trade in run["trades"]]
                 for label, run in runs.items()}
    comparison = [_comparison_row(period, runs[_label(period)], len(relevant), movements[_label(period)])
                  for period in cfg["holding_periods"]]
    timeout_rows = timeout_analysis(frame, baseline, cfg, spec, funding)
    all_ids = sorted({str(trade["signal_id"]) for run in runs.values() for trade in run["trades"]})
    period_by_label = {_label(period): period for period in cfg["holding_periods"]}
    trade_by_run = {label: {str(trade["signal_id"]): trade for trade in run["trades"]}
                    for label, run in runs.items()}
    movement_by_run = {label: {str(trade["signal_id"]): metrics
                               for trade, metrics in zip(run["trades"], movements[label])}
                       for label, run in runs.items()}
    trade_rows = [{"signal_id": sid,
                   **{f"{label}_{field}": trade_by_run[label].get(sid, {}).get(field)
                      for label in runs for field in
                      ("entry_index", "exit_index", "exit_reason", "net_pnl", "realized_r")},
                   **{f"{label}_{field}": movement_by_run[label].get(sid, {}).get(field)
                      for label in runs for field in
                      ("mfe_pct", "mae_pct", "mfe_time", "max_favorable_r",
                       "profit_capture_ratio", "uncaptured_gross_profit")}}
                  for sid in all_ids]
    skip_rows = []
    signal_by_id = {str(signal["signal_id"]): signal for signal in relevant}
    for label, run in runs.items():
        for skipped in run["skipped_signals"]:
            row = {"holding_period": label, **skipped}
            if skipped["reason"] == "POSITION_ALREADY_OPEN":
                hypothetical = simulate_trades(frame, [signal_by_id[str(skipped["signal_id"])]],
                                                {**cfg, "max_holding_bars": period_by_label[label]}, "OPPOSITE_ZONE",
                                                spec=spec, funding=funding, calculation_end=end)
                if hypothetical["trades"]:
                    candidate = hypothetical["trades"][0]
                    row.update(independent_exit_reason=candidate["exit_reason"],
                               independent_net_pnl=candidate["net_pnl"])
            skip_rows.append(row)
    curves = pd.DataFrame({"index": range(end), "time": frame.timestamp.astype(str),
                           **{f"equity_{label}": run["equity_curve"].equity for label, run in runs.items()},
                           **{f"drawdown_{label}": run["equity_curve"].drawdown_pct for label, run in runs.items()}})
    result = {"enabled": True, "comparison": comparison, "timeout_analysis": timeout_rows,
              "trade_comparison": trade_rows, "skipped_signals": skip_rows, "runs": runs}
    if output is not None:
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(comparison).drop(columns=["by_side"]).to_csv(out / "holding_period_comparison.csv", index=False)
        (out / "holding_period_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        pd.DataFrame(trade_rows).to_csv(out / "holding_period_trade_comparison.csv", index=False)
        pd.DataFrame(timeout_rows).to_csv(out / "timeout_trade_analysis.csv", index=False)
        (out / "timeout_trade_analysis.json").write_text(json.dumps(timeout_rows, indent=2), encoding="utf-8")
        curves.to_csv(out / "holding_period_equity_curves.csv", index=False)
        pd.DataFrame(skip_rows).to_csv(out / "holding_period_skipped_signals.csv", index=False)
        (out / "holding_period_config.yaml").write_text(
            yaml.safe_dump({**cfg, "tp_mode": "OPPOSITE_ZONE"}, sort_keys=False, allow_unicode=True),
            encoding="utf-8")
        _plots(out, runs, comparison)
        result["directory"] = str(out)
    return result
