from types import SimpleNamespace

import pandas as pd
import pytest

from src.regression_zones import geometry, interaction, residual_width, zone_half_width
from src.trend_channel import build_channel_state
from test_channel_research import candles, pivot_frame


def test_zone_width_modes_and_residual_metrics():
    pivots = [{"index": 0, "price": 10}, {"index": 1, "price": 13}, {"index": 2, "price": 14}]
    assert residual_width(pivots, 2, 10, "MAE") == pytest.approx(1 / 3)
    assert residual_width(pivots, 2, 10, "MEDIAN_ABS") == 0
    assert residual_width(pivots, 2, 10, "RMSE") == pytest.approx((1 / 3) ** .5)
    assert zone_half_width("ATR", 4, .25, 2, 1) == 1
    assert zone_half_width("RESIDUAL", 4, .25, 2, 1) == 2
    assert zone_half_width("HYBRID", 4, .25, 2, 1) == 2


def test_geometry_and_touch_modes_and_breakout():
    version = SimpleNamespace(k_high=0, b_high=110, k_low=0, b_low=90,
                              upper_zone_half_width=2, lower_zone_half_width=3)
    bounds = geometry(version, 5)
    assert bounds == {"upper_mid": 110, "upper_inner": 108, "upper_outer": 112,
                      "lower_mid": 90, "lower_inner": 93, "lower_outer": 87}
    wick = SimpleNamespace(high=109, low=100, close=105)
    assert interaction(wick, bounds, "wick_touch")["upper_touch"]
    assert not interaction(wick, bounds, "close_touch")["upper_touch"]
    assert interaction(SimpleNamespace(high=115, low=113, close=113), bounds)["upper_breakout"]
    assert not interaction(SimpleNamespace(high=115, low=113, close=113), bounds, breakout_tolerance=2)["upper_breakout"]
    assert interaction(SimpleNamespace(high=115, low=113, close=113), bounds, breakout_tolerance=2)["upper_state"] == "ABOVE_UPPER_ZONE"


def test_zone_versions_freeze_width_and_do_not_use_future_atr():
    frame = candles([100] * 32)
    pivots = pivot_frame()
    full, history = build_channel_state(frame, pivots, atr_period=2, equal_pivot_atr_tolerance=0,
                                        zone_mode="ATR", zone_atr_multiplier=.25)
    prefix, _ = build_channel_state(frame.iloc[:21], pivots[pivots.confirmed_index < 21], atr_period=2,
                                    equal_pivot_atr_tolerance=0, zone_mode="ATR", zone_atr_multiplier=.25)
    assert full
    assert full[0].upper_zone_half_width == pytest.approx(.5)
    assert full[0].upper_zone_half_width == prefix[0].upper_zone_half_width
    assert full[0].observed_zone_metrics["observed_candles"] > 0
    assert history.loc[full[0].formed_index, "upper_inner"] < history.loc[full[0].formed_index, "upper"]
    assert full[0].as_record()["upper_outer"]["intercept"] > full[0].b_high
