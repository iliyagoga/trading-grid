from copy import deepcopy

import pandas as pd
import pytest

from src.risk_research import RISK_LEVELS, run_risk_research
from src.trade_backtest import simulate_trades, validate_trade_config


def test_five_independent_risk_levels_keep_72_bars_and_threefold_leverage(tmp_path):
    frame = pd.DataFrame([(105., 107., 99., 104.), (104., 108., 101., 105.),
                          (105., 106., 103., 105.), (105., 120., 104., 119.)],
                         columns=["open", "high", "low", "close"])
    frame.insert(0, "timestamp", pd.date_range("2026-01-01", periods=len(frame), freq="h", tz="UTC"))
    signal = {"signal_id": "s1", "channel_id": 1, "channel_version_id": 2,
              "channel_direction": "UP", "channel_state_at_signal": "CONFIRMED",
              "signal_type": "LONG", "touch_index": 0, "touch_time": str(frame.timestamp.iloc[0]),
              "signal_index": 1, "signal_time": str(frame.timestamp.iloc[1]),
              "atr_at_signal": 2., "k_high": 0., "b_high": 120.,
              "k_low": 0., "b_low": 100., "upper_zone_half_width": 2.,
              "lower_zone_half_width": 2.}
    cfg = validate_trade_config({"risk_per_trade": .01, "leverage": 5.,
                                 "entry_fee_rate": 0., "exit_fee_rate": 0.,
                                 "slippage_bps": 0.})
    original = deepcopy(cfg)
    study = run_risk_research(frame, [signal], cfg, output=tmp_path)
    assert cfg == original
    assert len(study["comparison"]) == len(RISK_LEVELS) == 5
    baseline = simulate_trades(frame, [signal],
                               {**cfg, "leverage": 3., "max_holding_bars": 72}, "OPPOSITE_ZONE")
    assert study["runs"]["1%"]["trades"] == baseline["trades"]
    assert all(run["trades"][0]["leverage"] == 3. for run in study["runs"].values())
    assert study["runs"]["5%"]["trades"][0]["quantity"] > study["runs"]["1%"]["trades"][0]["quantity"]
    assert study["runs"]["5%"]["summary"]["final_capital"] > study["runs"]["1%"]["summary"]["final_capital"]
    assert (tmp_path / "risk_comparison.csv").exists()
    assert (tmp_path / "risk_trade_comparison.csv").exists()
    assert (tmp_path / "risk_equity_curves.csv").exists()
    assert (tmp_path / "risk_comparison.png").exists()
    capped = run_risk_research(frame, [signal],
                               {**cfg, "margin_fraction": .05, "max_margin_fraction": .05})
    assert capped["comparison"][-1]["margin_cap_bound_trades"] == 1
    assert capped["comparison"][-1]["average_effective_initial_risk_pct"] < 5.
