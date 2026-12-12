import pandas as pd
import pytest
from copy import deepcopy

from src.trade_backtest import (TP_MODES, compare_tp_modes, run_trade_backtest,
                                simulate_trades, stop_loss, take_profit, trade_statistics,
                                validate_trade_config)


def candles(rows):
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    frame.insert(0, "timestamp", pd.date_range("2026-01-01", periods=len(frame), freq="h", tz="UTC"))
    return frame


def signal(frame, side="LONG", index=1, touch=0, signal_id="s1"):
    return {"signal_id": signal_id, "channel_id": 1, "channel_version_id": 2,
            "channel_direction": "UP" if side == "LONG" else "DOWN",
            "channel_state_at_signal": "CONFIRMED", "signal_type": side,
            "touch_index": touch, "touch_time": str(frame.timestamp.iloc[touch]),
            "signal_index": index, "signal_time": str(frame.timestamp.iloc[index]),
            "atr_at_signal": 2., "health_score": .8,
            "k_high": 0., "b_high": 120., "k_low": 0., "b_low": 100.,
            "upper_zone_half_width": 2., "lower_zone_half_width": 2.}


def settings(**overrides):
    return validate_trade_config({"entry_fee_rate": 0., "exit_fee_rate": 0., "slippage_bps": 0., **overrides})


def test_long_next_open_frozen_stop_and_three_targets():
    frame = candles([(105, 107, 99, 104), (104, 108, 101, 105),
                     (105, 106, 103, 105), (105, 124, 104, 120)])
    s = signal(frame)
    assert stop_loss(frame, s, 2, settings()) == (96., 99.)
    expected = {"RISK_REWARD": 123., "CHANNEL_WIDTH": 110., "OPPOSITE_ZONE": 118.}
    for mode in TP_MODES:
        assert take_profit(s, 2, 105., 96., settings(), mode)[0] == expected[mode]
        trade = simulate_trades(frame, [s], settings(), mode)["trades"][0]
        assert trade["entry_index"] == 2
        assert trade["entry_price"] == 105.
        assert trade["stop_loss"] == 96.
        assert trade["take_profit"] == expected[mode]
        assert trade["exit_reason"] == "TAKE_PROFIT"
        assert trade["exit_index"] == 3


def test_short_and_stop_first_conflict_excludes_exit_bar_extremes():
    frame = candles([(115, 121, 112, 115), (115, 119, 111, 115),
                     (115, 125, 96, 114)])
    s = signal(frame, "SHORT")
    trade = simulate_trades(frame, [s], settings(), "RISK_REWARD")["trades"][0]
    assert trade["stop_loss"] == 124.
    assert trade["take_profit"] == 97.
    assert trade["exit_reason"] == "STOP_LOSS"
    assert trade["intrabar_conflict"]
    assert trade["exit_bar_extremes_excluded"]
    assert trade["mfe_pct"] == 0.


def test_gap_stop_slippage_fees_and_fixed_risk():
    frame = candles([(105, 107, 99, 104), (104, 108, 101, 105),
                     (105, 106, 103, 105), (94, 95, 93, 94)])
    cfg = settings(entry_fee_rate=.0005, exit_fee_rate=.0005, slippage_bps=2.)
    run = simulate_trades(frame, [signal(frame)], cfg, "RISK_REWARD")
    trade = run["trades"][0]
    assert trade["exit_reason"] == "STOP_LOSS"
    assert trade["entry_price"] == pytest.approx(105 * 1.0002)
    assert trade["exit_price"] == pytest.approx(94 * .9998)
    assert trade["quantity"] * (abs(trade["entry_price"] - 96 * .9998)
                                 + trade["entry_price"] * .0005 + 96 * .9998 * .0005) == pytest.approx(10.)
    assert trade["net_pnl"] == pytest.approx(trade["gross_pnl"] - trade["entry_fee"] - trade["exit_fee"])
    assert trade["realized_r"] < -1  # gap risk can exceed the planned risk
    assert run["summary"]["total_trading_cost"] > run["summary"]["total_fees"]


def test_timeout_skipped_open_position_and_prefix_consistency():
    frame = candles([(105, 107, 99, 104), (104, 108, 101, 105),
                     (105, 106, 103, 105), (105, 107, 103, 106),
                     (106, 108, 104, 107), (107, 109, 105, 108)])
    signals = [signal(frame), signal(frame, index=2, touch=1, signal_id="s2")]
    cfg = settings(max_holding_bars=2)
    full = simulate_trades(frame, signals, cfg, "RISK_REWARD")
    prefix = simulate_trades(frame.iloc[:5], signals, cfg, "RISK_REWARD")
    assert full["trades"][0]["exit_reason"] == "TIMEOUT"
    assert full["trades"][0]["exit_index"] == 3
    assert full["trades"] == prefix["trades"]
    assert full["skipped_signals"][0]["reason"] == "POSITION_ALREADY_OPEN"


def test_three_modes_have_independent_cash_and_common_signal_comparison():
    frame = candles([(105, 107, 99, 104), (104, 108, 101, 105),
                     (105, 106, 103, 105), (105, 112, 104, 110),
                     (110, 125, 108, 120)])
    result = run_trade_backtest(frame, [signal(frame)], settings())
    assert set(result["runs"]) == set(TP_MODES)
    comparison, common = compare_tp_modes(result["runs"])
    assert len(comparison) == 3 and len(common) == 1
    assert result["runs"]["CHANNEL_WIDTH"]["trades"][0]["exit_index"] == 3
    assert result["runs"]["RISK_REWARD"]["trades"][0]["exit_index"] == 4
    assert result["runs"]["RISK_REWARD"]["trades"][0]["stop_loss"] == 96.


def test_profit_factor_drawdown_and_end_of_data():
    curve = pd.DataFrame({"equity": [1000, 900, 1100], "drawdown_pct": [0, -10, 0],
                          "in_position": [False, True, True]})
    trades = [{"net_pnl": 20., "realized_r": 2., "exit_reason": "TAKE_PROFIT",
               "holding_bars": 2, "entry_fee": 0., "exit_fee": 0.,
               "entry_slippage_cost": 0., "exit_slippage_cost": 0., "funding_pnl": 0.,
               "side": "LONG", "channel_state_at_signal": "CONFIRMED", "channel_id": 1,
               "margin": 100., "contracts": None},
              {"net_pnl": -10., "realized_r": -1., "exit_reason": "STOP_LOSS",
               "holding_bars": 1, "entry_fee": 0., "exit_fee": 0.,
               "entry_slippage_cost": 0., "exit_slippage_cost": 0., "funding_pnl": 0.,
               "side": "SHORT", "channel_state_at_signal": "FORMING", "channel_id": 2,
               "margin": 100., "contracts": None}]
    stats = trade_statistics(trades, [], curve, settings(), "disabled")
    assert stats["profit_factor"] == 2.
    assert stats["max_drawdown_pct"] == -10.
    assert stats["by_side"]["LONG"]["trades"] == 1
    frame = candles([(105, 107, 99, 104), (104, 108, 101, 105), (105, 106, 103, 105)])
    end = simulate_trades(frame, [signal(frame)], settings(), "RISK_REWARD")
    assert end["trades"][0]["exit_reason"] == "END_OF_DATA"
    assert end["summary"]["end_of_data_trades"] == 1


def test_contract_steps_minimum_and_tick_price():
    frame = candles([(105, 107, 99, 104), (104, 108, 101, 105),
                     (105, 106, 103, 105), (105, 124, 104, 120)])
    spec = {"ctVal": 1., "ctValCcy": "ATOM", "base_currency": "ATOM",
            "lotSz": 1., "minSz": 1., "tickSz": .01}
    run = simulate_trades(frame, [signal(frame)], settings(slippage_bps=2.),
                          "RISK_REWARD", spec=spec)
    trade = run["trades"][0]
    assert trade["contracts"] == int(trade["contracts"])
    assert trade["quantity"] == trade["contracts"]
    assert trade["entry_price"] == 105.03
    assert round(trade["stop_loss"] / .01) * .01 == pytest.approx(trade["stop_loss"])
    too_small = simulate_trades(frame, [signal(frame)], settings(initial_capital=10.),
                                "RISK_REWARD", spec=spec)
    assert too_small["summary"]["opened_trades"] == 0
    assert too_small["summary"]["skip_reasons"] == {"INSUFFICIENT_CAPITAL": 1}


def test_prefix_is_causal_and_does_not_mutate_signals():
    frame = candles([(105, 107, 99, 104), (104, 108, 101, 105),
                     (105, 106, 103, 105), (105, 110, 104, 108),
                     (108, 125, 107, 120), (120, 130, 119, 125)])
    signals = [signal(frame)]
    original = deepcopy(signals)
    cfg = settings()
    short = simulate_trades(frame.iloc[:5], signals, cfg, "RISK_REWARD")
    full = simulate_trades(frame, signals, cfg, "RISK_REWARD")
    assert short["trades"] == full["trades"]
    assert signals == original
    assert run_trade_backtest(frame, signals, {**cfg, "backtest_enabled": False}) == {"enabled": False}


def test_funding_only_when_data_available():
    frame = candles([(105, 107, 99, 104), (104, 108, 101, 105),
                     (105, 106, 103, 105), (105, 107, 104, 106),
                     (106, 108, 105, 107)])
    cfg = settings(enable_funding=True, max_holding_bars=3)
    no_data = simulate_trades(frame, [signal(frame)], cfg, "RISK_REWARD")
    assert no_data["summary"]["funding_status"] == "missing_data"
    funding = pd.DataFrame({"timestamp": [frame.timestamp.iloc[3]], "fundingRate": [.01]})
    with_data = simulate_trades(frame, [signal(frame)], cfg, "RISK_REWARD", funding=funding)
    trade = with_data["trades"][0]
    assert with_data["summary"]["funding_status"] == "available"
    assert trade["funding_pnl"] == pytest.approx(-trade["quantity"] * frame.close.iloc[3] * .01)
    assert with_data["summary"]["final_capital"] == pytest.approx(
        no_data["summary"]["final_capital"] + trade["funding_pnl"])
