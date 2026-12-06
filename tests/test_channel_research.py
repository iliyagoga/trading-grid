import json

import pandas as pd
import pytest

from src.channel_comparison import compare_channels
from src.channel_evaluation import evaluate_forecast
from src.charting import validate_chart_config
from src.trend_channel import build_channel_state, fit_regression, summarize_channels


def candles(prices):
    return pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=len(prices), freq="h", tz="UTC"),
                         "open": prices, "high": [p + 1 for p in prices], "low": [p - 1 for p in prices], "close": prices})


def pivot_frame():
    rows = []
    for i, (kind, price) in enumerate([("HIGH", 120), ("LOW", 95), ("HIGH", 115), ("LOW", 90),
                                       ("HIGH", 110), ("LOW", 85), ("HIGH", 105), ("LOW", 80)]):
        index = 2 + i * 3
        rows.append({"kind": kind, "index": index, "price": price,
                     "pivot_time": pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(hours=index),
                     "confirmed_index": index + 1, "confirmed_at": pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(hours=index + 1)})
    return pd.DataFrame(rows)


def test_wls_decay_one_equals_ols_and_two_point_quality_is_unavailable():
    points = [{"index": i, "price": p} for i, p in ((2, 10), (6, 14), (9, 15), (14, 17))]
    ols = fit_regression(points)
    weighted = fit_regression(points, "WLS", 1)
    assert weighted["slope"] == pytest.approx(ols["slope"])
    assert weighted["intercept"] == pytest.approx(ols["intercept"])
    assert weighted["weights"] == [1] * 4
    assert fit_regression(points[:2])["r2"] is None
    assert fit_regression(points, "WLS", .5)["weights"] == [.125, .25, .5, 1]


@pytest.mark.parametrize("prices,direction", [([120, 115, 110, 105], "DOWN"), ([105, 110, 115, 120], "UP")])
def test_stable_trend_slope(prices, direction):
    points = [{"index": i * 4, "price": price} for i, price in enumerate(prices)]
    fit = fit_regression(points, "WLS", .9)
    assert (fit["slope"] > 0) == (direction == "UP")
    assert fit["r2"] == pytest.approx(1)


@pytest.mark.parametrize("prices,accelerating", [([100, 103, 107, 112], True), ([100, 106, 111, 115], False)])
def test_weighted_fit_tracks_speed_change(prices, accelerating):
    points = [{"index": i * 4, "price": price} for i, price in enumerate(prices)]
    ols = fit_regression(points)
    recent = fit_regression(points, "WLS", .5)
    assert (recent["slope"] > ols["slope"]) == accelerating


def test_insufficient_extremes_leave_channel_undefined():
    frame = candles([100] * 16)
    versions, history = build_channel_state(frame, pivot_frame().iloc[:3], atr_period=2)
    assert versions == []
    assert (history.state == "UNDEFINED").all()


def test_channel_versions_are_causal_and_immutable():
    frame = candles([100] * 32)
    pivots = pivot_frame()
    versions, history = build_channel_state(frame, pivots, regression_mode="WLS", weight_decay=.9,
                                            atr_period=2, equal_pivot_atr_tolerance=0)
    assert any(v.state == "FORMING" for v in versions)
    assert any(v.state == "CONFIRMED" for v in versions)
    assert all(v.formed_index >= max(p["confirmed_index"] for p in v.high_pivots + v.low_pivots) for v in versions)
    assert all(v.high_pivots_count == len(v.high_pivots) and v.low_pivots_count == len(v.low_pivots) for v in versions)
    assert versions[0].channel_id == versions[1].channel_id
    assert versions[0].active_until_index == versions[1].formed_index
    with pytest.raises(Exception):
        versions[0].k_high = 0
    short, _ = build_channel_state(frame.iloc[:21], pivots[pivots.confirmed_index < 21], regression_mode="WLS",
                                   weight_decay=.9, atr_period=2, equal_pivot_atr_tolerance=0)
    assert [v.as_record() for v in versions if v.formed_index < 21][:-1] == [v.as_record() for v in short][:-1]
    assert summarize_channels(versions, len(frame))[0]["forming_at_index"] is not None
    assert history.state.isin(["UNDEFINED", "FORMING", "CONFIRMED"]).all()


def test_forecast_reports_incomplete_without_future_prices():
    frame = candles([100] * 32)
    versions, _ = build_channel_state(frame, pivot_frame(), atr_period=2, equal_pivot_atr_tolerance=0)
    result = evaluate_forecast(frame, versions[-1], 29, [2, 12], atr_period=2)
    assert result.iloc[0]["evaluated_candles"] == 2
    assert result.iloc[1]["status"] == "incomplete"
    assert result.iloc[1]["evaluated_candles"] == 3


def test_small_parameter_comparison_writes_csv(tmp_path):
    prices = [100, 120, 105, 125, 110, 130, 115, 135, 120, 140, 125, 145] * 3
    cfg = validate_chart_config({"data": {"instrument": "BTC-USDT-SWAP", "timeframe": "1H", "start_date": "2025-01-01", "end_date": "2025-01-03"},
                                 "zigzag": {"atr_period": 2, "min_bars_between_pivots": 1, "depth": 1},
                                 "channel": {"evaluation_horizon": 2, "equal_pivot_atr_tolerance": 0}})
    path = tmp_path / "comparison.csv"
    result = compare_channels(candles(prices), cfg, path, deviations=(2,), depths=(1,), modes=("OLS", "WLS"), decays=(1,), violations=(1,))
    assert len(result) == 2
    assert path.exists()
    assert set(result.regression_mode) == {"OLS", "WLS"}
