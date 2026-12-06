import pandas as pd
import pytest

from src.zigzag import calculate_zigzag
from src.trend_channel import build_channel, build_channel_state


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
    prices = [100, 110, 120, 105, 90, 100, 120, 100, 80, 100, 120, 100, 80, 100, 120]
    frame = candles(prices)
    pivots = calculate_zigzag(frame, 10, 1, "percent")
    versions, history = build_channel_state(frame, pivots, 3, 3)
    assert history.valid.any()
    assert len(versions) >= 2
    assert versions[0].active_until_index == versions[1].formed_index
    assert all(p["confirmed_index"] <= v.formed_index for v in versions for p in v.high_pivots + v.low_pivots)
    assert all(len(v.high_pivots) == 3 and len(v.low_pivots) == 3 for v in versions)
    for end in range(1, len(frame) + 1):
        prefix = calculate_zigzag(frame.iloc[:end], 10, 1, "percent")
        partial = build_channel(frame.iloc[:end], prefix, 3, 3)
        pd.testing.assert_series_equal(history.iloc[end - 1], partial.iloc[-1], check_exact=False)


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
    frame = candles([100] * 12)
    pivots = pd.DataFrame([
        {"kind": "HIGH", "index": 0, "price": 120, "confirmed_index": 1},
        {"kind": "LOW", "index": 1, "price": 90, "confirmed_index": 2},
        {"kind": "HIGH", "index": 3, "price": 126, "confirmed_index": 4},
        {"kind": "LOW", "index": 4, "price": 96, "confirmed_index": 5},
        {"kind": "HIGH", "index": 6, "price": 132, "confirmed_index": 7},
        {"kind": "LOW", "index": 7, "price": 102, "confirmed_index": 8},
    ])
    row = build_channel(frame, pivots, 3, 3).iloc[-1]
    assert row.valid
    assert row.k_high == pytest.approx(2)
    assert row.k_low == pytest.approx(2)
    assert row.r2_high == pytest.approx(1)
    assert row.r2_low == pytest.approx(1)
