import pandas as pd
import pytest
from src.grid_strategy import build_grid, entry_orders, profitable_step


def test_grid_has_count_intervals_and_no_future_data():
    candles = pd.DataFrame({"low": [10, 12, 0], "high": [20, 22, 100]})
    low, high, step, levels = build_grid(candles.iloc[:2], 2, 10)
    assert (low, high, step) == (10, 22, 1.2)
    assert len(levels) == 11
    assert levels[0] == 10 and levels[-1] == 22


def test_grid_requires_enough_closed_history():
    with pytest.raises(ValueError):
        build_grid(pd.DataFrame({"low": [1], "high": [2]}), 2, 10)


def test_entry_orders_are_both_sides_of_market():
    orders = entry_orders([90, 100, 110], 100, 1, pd.Timestamp("2025-01-01", tz="UTC"))
    assert [(o.level_index, o.side) for o in orders] == [(0, "long"), (2, "short")]


def test_step_must_cover_round_trip_costs():
    assert profitable_step(1, 100, 1, .0002, .02)
    assert not profitable_step(.01, 100, 1, .0002, .02)


def test_boundary_extension_expands_by_percentage_of_original_range():
    candles = pd.DataFrame({"low": [10, 10], "high": [20, 20]})
    low, high, step, levels = build_grid(candles, 2, 2, extension_pct=10)
    assert (low, high, step) == (9, 21, 6)
    assert levels == [9, 15, 21]
