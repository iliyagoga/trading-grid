import pandas as pd
import pytest

from src.zigzag import calculate_zigzag
from src.trend_channel import build_channel, build_channel_state, classify_pivots, _structure_suffix


def candles(prices):
    return pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=len(prices), freq="h", tz="UTC"),
                         "open": prices, "high": [p + 1 for p in prices], "low": [p - 1 for p in prices], "close": prices})


def test_percent_pivots_confirmation_and_spacing():
    frame = candles([100, 110, 120, 105, 90, 100, 120])
    pivots = calculate_zigzag(frame, 10, 2, "percent")
    assert pivots.kind.tolist() == ["LOW", "HIGH", "LOW"]
    assert pivots["index"].tolist() == [0, 2, 4]
    assert pivots.price.tolist() == [100, 120, 90]
    assert pivots.confirmed_index.tolist() == [1, 3, 5]
    assert calculate_zigzag(frame.iloc[:3], 10, 2, "percent").kind.tolist() == ["LOW"]
    assert all(pivots["index"].diff().dropna() >= 2)


def test_depth_keeps_pivots_unconfirmed_until_enough_bars():
    frame = candles([100, 120, 110, 108, 107, 130, 110, 108, 107])
    pivots = calculate_zigzag(frame, 10, 1, "percent", 14, depth=3)
    assert not pivots.empty
    assert all(pivots.confirmed_index - pivots["index"] >= 3)


def test_atr_needs_warmup_and_uses_current_candles_only():
    frame = candles([100, 100, 100, 110, 90, 110, 90, 110])
    pivots = calculate_zigzag(frame, 1, 1, "ATR", 3)
    assert not pivots.empty
    assert pivots.confirmed_index.min() >= 2
    for end in range(1, len(frame) + 1):
        prefix = calculate_zigzag(frame.iloc[:end], 1, 1, "ATR", 3)
        expected = pivots[pivots.confirmed_index < end].reset_index(drop=True)
        if expected.empty:
            assert prefix.empty
        else:
            pd.testing.assert_frame_equal(prefix, expected)


def test_channel_uses_only_confirmed_pivots_and_does_not_repaint():
    frame = candles([100] * 19)
    pivots = pd.DataFrame([
        {"kind": kind, "index": index, "price": price, "confirmed_index": index + 1}
        for kind, index, price in [("HIGH", 1, 120), ("LOW", 3, 90), ("HIGH", 5, 115),
                                   ("LOW", 7, 85), ("HIGH", 9, 110), ("LOW", 11, 80),
                                   ("HIGH", 13, 105), ("LOW", 15, 75)]
    ])
    versions, history = build_channel_state(frame, pivots, 3, 3, atr_period=2)
    assert history.valid.any()
    assert len(versions) >= 2
    assert versions[0].active_until_index == versions[1].formed_index
    assert all(p["confirmed_index"] <= v.formed_index for v in versions for p in v.high_pivots + v.low_pivots)
    assert versions[-1].high_pivots_count == 3
    assert versions[-1].low_pivots_count == 3
    assert versions[-1].structure_start_index == 5
    assert all(v.direction == "DOWN" for v in versions)
    for end in range(1, len(frame) + 1):
        prefix = pivots[pivots.confirmed_index < end]
        partial = build_channel(frame.iloc[:end], prefix, 3, 3, atr_period=2)
        pd.testing.assert_series_equal(history.iloc[end - 1], partial.iloc[-1], check_exact=False)


def test_pivot_classification_uses_atr_tolerance():
    frame = candles([100] * 20)
    pivots = pd.DataFrame([
        {"kind": "HIGH", "index": 2, "price": 120, "confirmed_index": 3},
        {"kind": "LOW", "index": 4, "price": 90, "confirmed_index": 5},
        {"kind": "HIGH", "index": 6, "price": 120.3, "confirmed_index": 7},
        {"kind": "LOW", "index": 8, "price": 89.7, "confirmed_index": 9},
        {"kind": "HIGH", "index": 10, "price": 119, "confirmed_index": 11},
        {"kind": "LOW", "index": 12, "price": 91, "confirmed_index": 13},
    ])
    labels = classify_pivots(frame, pivots, atr_period=2, equal_pivot_atr_tolerance=0.2).classification.tolist()
    assert labels == ["", "", "EQH", "EQL", "LH", "HL"]


def test_one_violation_keeps_structure_and_second_ends_it():
    frame = candles([100] * 22)
    pivots = pd.DataFrame([
        {"kind": kind, "index": index, "price": price, "confirmed_index": index + 1}
        for kind, index, price in [("HIGH", 1, 120), ("LOW", 3, 90), ("HIGH", 5, 115),
                                   ("LOW", 7, 85), ("HIGH", 9, 110), ("LOW", 11, 80),
                                   ("HIGH", 13, 116), ("LOW", 15, 75), ("HIGH", 17, 117)]
    ])
    versions, history = build_channel_state(frame, pivots, 3, 3, atr_period=2)
    classified = classify_pivots(frame, pivots, atr_period=2).to_dict("records")
    one_violation = _structure_suffix(classified[:-1], "DOWN", 16, 1, None)
    assert one_violation is not None
    assert one_violation[0][0]["index"] == 5
    assert one_violation[1] == 1
    assert _structure_suffix(classified, "DOWN", 18, 1, None) is None
    # A second classification violation alone does not complete the trend.
    assert versions[-1].completed_at_index is None
    assert history.loc[18, "state"] != "COMPLETED"


def test_max_lookback_caps_structure_start():
    frame = candles([100] * 19)
    pivots = pd.DataFrame([
        {"kind": kind, "index": index, "price": price, "confirmed_index": index + 1}
        for kind, index, price in [("HIGH", 1, 120), ("LOW", 3, 90), ("HIGH", 5, 115),
                                   ("LOW", 7, 85), ("HIGH", 9, 110), ("LOW", 11, 80),
                                   ("HIGH", 13, 105), ("LOW", 15, 75)]
    ])
    versions, _ = build_channel_state(frame, pivots, 3, 3, max_lookback_bars=12, atr_period=2)
    assert versions
    assert versions[-1].structure_start_index >= versions[-1].formed_index - 12


def test_crossed_channel_is_invalid():
    frame = candles([100] * 12)
    pivots = pd.DataFrame([
        {"kind": "HIGH", "index": 0, "price": 120, "confirmed_index": 1},
        {"kind": "LOW", "index": 1, "price": 90, "confirmed_index": 2},
        {"kind": "HIGH", "index": 3, "price": 100, "confirmed_index": 4},
        {"kind": "LOW", "index": 4, "price": 110, "confirmed_index": 5},
        {"kind": "HIGH", "index": 6, "price": 80, "confirmed_index": 7},
        {"kind": "LOW", "index": 7, "price": 130, "confirmed_index": 8},
    ])
    history = build_channel(frame, pivots, 3, 3)
    assert not history.valid.iloc[-1]
    assert pd.isna(history.upper.iloc[-1])


def test_regression_coefficients():
    frame = candles([100] * 16)
    pivots = pd.DataFrame([
        {"kind": "HIGH", "index": 0, "price": 120, "confirmed_index": 1},
        {"kind": "LOW", "index": 1, "price": 90, "confirmed_index": 2},
        {"kind": "HIGH", "index": 3, "price": 126, "confirmed_index": 4},
        {"kind": "LOW", "index": 4, "price": 96, "confirmed_index": 5},
        {"kind": "HIGH", "index": 6, "price": 132, "confirmed_index": 7},
        {"kind": "LOW", "index": 7, "price": 102, "confirmed_index": 8},
        {"kind": "HIGH", "index": 9, "price": 138, "confirmed_index": 10},
        {"kind": "LOW", "index": 10, "price": 108, "confirmed_index": 11},
    ])
    row = build_channel(frame, pivots, 3, 3, breakout_confirmation_bars=100,
                        freeze_channel_during_breakout=False).iloc[-1]
    assert row.valid
    assert row.k_high == pytest.approx(2)
    assert row.k_low == pytest.approx(2)
    assert row.r2_high == pytest.approx(1)
    assert row.r2_low == pytest.approx(1)
