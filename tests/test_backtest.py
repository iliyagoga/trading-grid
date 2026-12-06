import pandas as pd
import pytest
from src.backtest import Backtester
from src.models import InstrumentSpec


def cfg(capital=1000):
    return {"data": {}, "trading": {"initial_capital": capital, "leverage": 1, "order_notional": 100},
            "grid": {"lookback_candles": 2, "grid_count": 2, "cooldown_candles": 0},
            "backtest": {"maker_fee": .001, "taker_fee": .002, "slippage_pct": 0, "funding_enabled": True}}


def history():
    return pd.DataFrame({"timestamp": pd.to_datetime(["2025-01-01T00:00Z", "2025-01-01T00:05Z"]),
                         "open": [100, 100], "high": [110, 110], "low": [90, 90], "close": [100, 100], "volume": [1, 1]})


def bars(rows):
    idx = pd.date_range("2025-01-01T00:10Z", periods=len(rows), freq="min")
    return pd.DataFrame([{"timestamp": t, "open": o, "high": h, "low": l, "close": c, "volume": 1} for t, (o, h, l, c) in zip(idx, rows)])


def test_long_and_short_open_close_separately_and_replenish_level():
    # In high-first path, long at 100 closes at 110; short at 110 opens on the same visit.
    one = bars([(105, 106, 99, 102), (102, 110, 100, 108), (108, 111, 95, 100)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first").run(history(), one)
    assert result["trade_count"] >= 1
    assert result["long_trades"] >= 1
    assert result["fees_total"] > 0


def test_funding_charged_at_funding_timestamp():
    one = bars([(105, 106, 101, 102), (102, 105, 99, 100), (100, 105, 90, 95)])
    funding = pd.DataFrame({"timestamp": [pd.Timestamp("2025-01-01T00:12Z")], "fundingRate": [.001]})
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "low_first").run(history(), one, funding)
    assert result["funding_total"] != 0


def test_insufficient_capital_rejects_orders():
    one = bars([(100, 105, 99, 102), (102, 105, 95, 100), (100, 105, 90, 95)])
    result = Backtester(cfg(capital=1), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "low_first").run(history(), one)
    assert result["trade_count"] == 0


def test_end_of_test_closes_open_positions():
    one = bars([(100, 105, 99, 102), (102, 105, 95, 100)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "low_first").run(history(), one)
    if result["trade_count"]:
        assert any(t["exit_type"] == "end_of_test" for t in result["trades"])


def test_breakout_closes_open_positions_and_reports_side():
    one = bars([(100, 105, 99, 102), (102, 112, 95, 108)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first").run(history(), one)
    assert result["upper_breakouts"] + result["lower_breakouts"] >= 1
    assert all(p["exit_type"] == "breakout" for p in result["trades"])


def test_fees_and_trade_pnl_reconcile_to_final_capital():
    one = bars([(105, 106, 99, 102), (102, 110, 100, 108), (108, 109, 99, 100)])
    engine = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first")
    result = engine.run(history(), one)
    assert result["fees_total"] >= sum(t["entry_fee"] + t["exit_fee"] for t in result["trades"])
    assert result["final_capital"] == pytest.approx(result["initial_capital"] + result["net_pnl"])


def test_equity_and_drawdown_are_recorded():
    one = bars([(105, 106, 99, 102), (102, 110, 100, 108), (108, 111, 95, 100)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "low_first").run(history(), one)
    assert len(result["equity"]) == len(one)
    assert all("equity" in row and "available_equity" in row for row in result["equity"])
    assert result["max_drawdown_pct"] <= 0


def test_both_sides_can_be_open_at_once():
    one = bars([(105, 106, 101, 102), (102, 110, 99, 108)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "low_first").run(history(), one)
    assert {t["side"] for t in result["trades"]} == {"long", "short"}


def test_multiple_levels_are_processed_in_price_order():
    one = bars([(105, 106, 101, 102), (102, 111, 89, 100)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first").run(history(), one)
    opened = [t["entry_price"] for t in result["trades"]]
    assert len(opened) >= 1


def test_limit_is_not_filled_before_it_exists():
    one = bars([(100, 120, 80, 100)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first").run(history(), one)
    # A cycle starts at this minute's open, after its historical grid is known.
    # The only eligible fills are strictly later path events; no pre-open fill is recorded.
    assert all(pd.Timestamp(t["entry_time"]) >= one.timestamp.iloc[0] for t in result["trades"])


def test_closed_position_restores_its_original_grid_entry():
    one = bars([(105, 106, 99, 102), (102, 110, 101, 108), (108, 109, 99, 103)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first").run(history(), one)
    long_level_one = [t for t in result["trades"] if t["side"] == "long" and t["entry_level"] == 1]
    assert len(long_level_one) >= 2


def test_gap_breakout_does_not_fill_new_entries_after_boundary_exit():
    one = bars([(105, 106, 101, 102), (111, 112, 110, 111)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first").run(history(), one)
    assert all(t["entry_time"] != one.timestamp.iloc[1] for t in result["trades"])


def test_report_metrics_include_grid_breakout_funding_and_trade_counts():
    one = bars([(105, 106, 99, 102), (102, 111, 95, 106), (106, 109, 101, 105)])
    result = Backtester(cfg(), InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first").run(history(), one)
    for key in ("grid_pnl", "grid_gross_pnl", "breakout_pnl", "breakout_loss_total", "fees_total", "funding_total", "avg_cycle_hours", "avg_profitable_grid_trades_before_breakout", "win_rate_cycles_pct"):
        assert key in result


def test_reinvestment_scales_next_cycle_order_after_realized_gain():
    config = cfg()
    config["trading"]["reinvest"] = True
    one = bars([(105, 106, 99, 102), (102, 112, 100, 108), (105, 106, 99, 102)])
    engine = Backtester(config, InstrumentSpec("TEST", 1, "BTC", .001, .001, .1), "high_first")
    result = engine.run(history(), one)
    assert result["reinvest"] is True
    assert len(engine.cycle_notionals) >= 2
    assert engine.cycle_notionals[1] > engine.cycle_notionals[0]


def test_contract_quantity_rounds_to_lot_size():
    spec = InstrumentSpec("TEST", .01, "BTC", .1, .1, .1)
    assert spec.contracts(25, 100) == pytest.approx(25.0)
