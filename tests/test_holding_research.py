import pandas as pd
import pytest

from src.holding_research import run_holding_research, timeout_analysis
from src.trade_backtest import simulate_trades, validate_trade_config


def sample(after="TP", second_signal=False):
    rows = [(105., 107., 99., 104.), (104., 108., 101., 105.)]
    rows += [(105., 106., 103., 105.) for _ in range(72)]
    rows += [(105., 120. if after in ("TP", "BOTH") else 106.,
              103. if after == "TP" else 94., 119. if after == "TP" else 95.)]
    rows += [(105., 106., 103., 105.) for _ in range(5)]
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    frame.insert(0, "timestamp", pd.date_range("2026-01-01", periods=len(frame), freq="h", tz="UTC"))
    def signal(index, sid, touch):
        return {"signal_id": sid, "channel_id": 1, "channel_version_id": 2,
                "channel_direction": "UP", "channel_state_at_signal": "CONFIRMED",
                "signal_type": "LONG", "touch_index": touch,
                "touch_time": str(frame.timestamp.iloc[touch]), "signal_index": index,
                "signal_time": str(frame.timestamp.iloc[index]), "atr_at_signal": 2.,
                "k_high": 0., "b_high": 120., "k_low": 0., "b_low": 100.,
                "upper_zone_half_width": 2., "lower_zone_half_width": 2.}
    signals = [signal(1, "first", 0)]
    if second_signal:
        signals.append(signal(73, "second", 72))
    return frame, signals


def cfg():
    return validate_trade_config({"holding_study_enabled": True, "entry_fee_rate": 0.,
                                  "exit_fee_rate": 0., "slippage_bps": 0.})


def test_72_reproduces_baseline_and_tp_after_timeout():
    frame, signals = sample()
    result = run_holding_research(frame, signals, cfg())
    ordinary = simulate_trades(frame, signals, cfg(), "OPPOSITE_ZONE")
    assert result["runs"]["72"]["trades"] == ordinary["trades"]
    timeout = result["timeout_analysis"][0]
    assert timeout["original_exit_time"] == str(frame.timestamp.iloc[73])
    assert timeout["extended_exit_reason"] == "TAKE_PROFIT"
    assert timeout["additional_holding_bars"] == 1
    assert timeout["original_tp_reached"] and not timeout["original_sl_reached"]
    assert timeout["additional_pnl"] > 0
    assert result["runs"]["UNLIMITED"]["trades"][0]["exit_reason"] == "TAKE_PROFIT"
    assert result["runs"]["UNLIMITED"]["trades"][0]["stop_loss"] == ordinary["trades"][0]["stop_loss"]


def test_sl_after_timeout_and_unrealized_profit_turns_into_loss():
    frame, signals = sample(after="SL")
    frame.loc[10, "high"] = 110.
    result = run_holding_research(frame, signals, cfg())
    timeout = result["timeout_analysis"][0]
    assert timeout["extended_exit_reason"] == "STOP_LOSS"
    assert timeout["original_sl_reached"] and not timeout["original_tp_reached"]
    assert timeout["mfe_before_timeout_pct"] > 0
    assert timeout["extended_net_pnl"] < 0
    assert result["comparison"][0]["exit_TIMEOUT"] == 1
    assert result["comparison"][-1]["exit_STOP_LOSS"] == 1


def test_longer_holding_skips_signal_and_prefix_does_not_see_future():
    frame, signals = sample(second_signal=True)
    result = run_holding_research(frame, signals, cfg())
    assert result["runs"]["72"]["summary"]["opened_trades"] == 2
    assert result["runs"]["UNLIMITED"]["summary"]["opened_trades"] == 1
    assert any(row["signal_id"] == "second" and row["independent_net_pnl"] > 0
               for row in result["skipped_signals"] if row["holding_period"] == "UNLIMITED")
    prefix = run_holding_research(frame.iloc[:74], signals, cfg())
    assert prefix["runs"]["72"]["trades"][0]["exit_reason"] == "TIMEOUT"
    assert prefix["timeout_analysis"][0]["evaluation_complete"] is False
    assert prefix["timeout_analysis"][0]["original_tp_reached"] is False


def test_post_timeout_intrabar_conflict_records_both_touches_and_stops_first():
    frame, signals = sample(after="BOTH")
    result = run_holding_research(frame, signals, cfg())
    row = result["timeout_analysis"][0]
    assert row["original_tp_reached"] and row["original_sl_reached"]
    assert row["intrabar_conflict"]
    assert row["first_level_reached"] == "STOP_LOSS"
    assert row["extended_net_pnl"] < 0


def test_unlimited_position_is_separate_end_of_data_outcome():
    frame, signals = sample()
    frame.loc[74:, ["open", "high", "low", "close"]] = [105., 106., 103., 105.]
    result = run_holding_research(frame, signals, cfg())
    row = result["timeout_analysis"][0]
    assert row["extended_exit_reason"] == "END_OF_DATA"
    assert not row["evaluation_complete"]
    assert not row["original_tp_reached"] and not row["original_sl_reached"]
    assert result["comparison"][-1]["exit_END_OF_DATA"] == 1
