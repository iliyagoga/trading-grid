import pandas as pd
import pytest

from src.trend_channel import build_channel_state, channel_geometry_valid, directional_slopes_valid, summarize_channels, _structure_suffix


def scenario(confirmed=False, spike=()):
    prices = [100.0 - 0.8 * i for i in range(44)]
    for index in spike:
        prices[index] = 150.0
    candles = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=len(prices), freq="h", tz="UTC"),
                            "open": prices, "high": [p + 1 for p in prices],
                            "low": [p - 1 for p in prices], "close": prices})
    values = [("HIGH", 0, 125), ("LOW", 1, 100),
              ("HIGH", 2, 120), ("LOW", 5, 95), ("HIGH", 8, 115), ("LOW", 11, 90),
              ("HIGH", 20, 105), ("LOW", 23, 75), ("HIGH", 26, 100),
              ("LOW", 29, 70), ("HIGH", 32, 95), ("LOW", 33, 65)]
    if not confirmed:
        values = values[:6]
    pivots = pd.DataFrame([{"kind": kind, "index": index, "price": price,
                            "confirmed_index": index + 1} for kind, index, price in values])
    return candles, pivots


def run(candles, pivots, **settings):
    return build_channel_state(candles, pivots, atr_period=2, equal_pivot_atr_tolerance=0,
                               zone_mode="ATR", zone_atr_multiplier=0, regression_mode="WLS",
                               breakout_confirmation_bars=3, breakout_distance_atr=.5, **settings)


def test_forming_breakout_does_not_end_structure():
    candles, pivots = scenario(spike=(15, 16, 17))
    versions, history = run(candles, pivots)
    assert history.state.iloc[15:18].eq("FORMING").all()
    assert len({v.channel_id for v in versions}) == 1
    assert all(v.completed_at_index is None for v in versions)


def test_invalid_forming_geometry_recovers_without_new_channel_id():
    candles, pivots = scenario(confirmed=True)
    pivots.loc[pivots["index"] == 20, "price"] = 130
    versions, history = run(candles, pivots)
    assert history.state.iloc[21] == "SEARCHING"
    assert history.valid.iloc[21] == False
    assert history.state.iloc[27] == "CONFIRMED"
    assert {v.channel_id for v in versions} == {1}
    assert all(v.completed_at_index is None for v in versions)


def test_confirming_fit_is_fresh_wls_then_stabilizes():
    candles, pivots = scenario(confirmed=True)
    versions, history = build_channel_state(candles, pivots, atr_period=2,
                                             equal_pivot_atr_tolerance=0, zone_mode="ATR",
                                             zone_atr_multiplier=0, regression_mode="STABLE_WLS")
    first_confirmed = next(v for v in versions if v.state == "CONFIRMED")
    assert first_confirmed.high_pivots_count >= 3
    assert first_confirmed.low_pivots_count >= 3
    assert first_confirmed.stability_high is None
    assert first_confirmed.k_high == pytest.approx(first_confirmed.baseline_high["slope"])
    assert any(v.stability_high is not None for v in versions if v.formed_index > first_confirmed.formed_index)
    assert len(summarize_channels(versions, len(candles), history)) == 1


def test_confirmed_breakout_stays_pending_until_structure_resolution():
    candles, pivots = scenario(confirmed=True, spike=(37, 38, 39))
    versions, history = run(candles, pivots)
    assert history.state.iloc[37:40].eq("BREAKOUT_PENDING").all()
    assert history.state.iloc[40] == "CONFIRMED"
    assert len({v.channel_id for v in versions}) == 1
    assert all(v.completed_at_index is None for v in versions)


def test_pending_breakout_still_consumes_confirmed_pivots():
    candles, pivots = scenario(confirmed=True, spike=(37, 38, 39))
    extra = pd.DataFrame([{"kind": "HIGH", "index": 37, "price": 90, "confirmed_index": 38}])
    pivots = pd.concat([pivots, extra], ignore_index=True)
    versions, history = run(candles, pivots)
    assert any(v.formed_index == 38 and v.high_pivots_count == 6 for v in versions)
    assert history.state.iloc[38] == "BREAKOUT_PENDING"
    assert len({v.channel_id for v in versions}) == 1


def test_sustained_breakout_can_replace_with_same_direction_channel():
    _, pivots = scenario(confirmed=True)
    prices = [100 - .8 * i if i < 37 else 150 for i in range(70)]
    candles = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=70, freq="h", tz="UTC"),
                            "open": prices, "close": prices, "high": [p + 1 for p in prices],
                            "low": [p - 1 for p in prices]})
    later = [("HIGH", 40, 170), ("LOW", 43, 130), ("HIGH", 46, 165), ("LOW", 49, 125),
             ("HIGH", 52, 160), ("LOW", 55, 120), ("HIGH", 58, 155), ("LOW", 61, 115)]
    pivots = pd.concat([pivots, pd.DataFrame([{"kind": kind, "index": index, "price": price,
                                              "confirmed_index": index + 1} for kind, index, price in later])], ignore_index=True)
    versions, history = run(candles, pivots)
    channels = summarize_channels(versions, len(candles), history)
    assert len(channels) == 2
    assert [c["direction"] for c in channels] == ["DOWN", "DOWN"]
    assert channels[0]["completed_at_index"] <= channels[1]["forming_at_index"]
    assert channels[0]["breakout_reason"] in ("confirmed_breakout_and_new_channel",
                                                "confirmed_breakout_and_structure_destroyed")
    assert channels[1]["confirmed_at_index"] is not None
    assert all(v.active_until_index <= channels[0]["completed_at_index"] for v in versions if v.channel_id == 1)


def test_slider_stops_lifecycle_after_calculation_end():
    candles, pivots = scenario(confirmed=True, spike=(37, 38, 39))
    versions, history = run(candles, pivots, calculation_end=39)
    assert history.state.iloc[38] == "BREAKOUT_PENDING"
    assert all(v.completed_at_index is None for v in versions)
    assert not (history.state.iloc[39:] == "COMPLETED").any()


def test_prefix_history_does_not_use_future_pivots():
    candles, pivots = scenario(confirmed=True, spike=(37, 38, 39))
    _, full = run(candles, pivots)
    for end in (14, 24, 31, 38, 40):
        _, prefix = run(candles.iloc[:end], pivots[pivots.confirmed_index < end])
        pd.testing.assert_frame_equal(full.iloc[:end].reset_index(drop=True),
                                      prefix.reset_index(drop=True), check_dtype=False)


def test_geometry_checks_direction_width_ratio_and_future_crossing():
    high = {"slope": -1.0, "intercept": 120.0}
    low = {"slope": -0.5, "intercept": 80.0}
    assert channel_geometry_valid("DOWN", high, low, 0, 10, 2.0, 0, 0, 20, .25, 5)
    assert not channel_geometry_valid("DOWN", high, low, 0, 10, 2.0, 0, 0, 100, .25, 5)
    assert not channel_geometry_valid("DOWN", high, low, 0, 10, 2.0, 19.8, 19.8, 20, .25, 5)
    assert not channel_geometry_valid("DOWN", {"slope": -.01, "intercept": 120}, low, 0, 10, 2.0, 0, 0, 20, .25, 5)
    assert not directional_slopes_valid("DOWN", .00010435, -.00086087, .0185, 214)


def test_upturn_start_is_same_with_different_older_history():
    def pivot(kind, index, price, label):
        return {"kind": kind, "index": index, "price": price,
                "classification": label, "confirmed_index": index + 1}
    shared = [pivot("LOW", 2, 114.16, "LL"), pivot("HIGH", 3, 145.18, "HH"),
              pivot("LOW", 4, 133.72, "HL"), pivot("HIGH", 5, 153.82, "HH"),
              pivot("LOW", 6, 136.15, "HL")]
    short = [pivot("LOW", 0, 121.50, ""), pivot("HIGH", 1, 131.22, ""), *shared]
    long = [pivot("LOW", -2, 120.53, "LL"), pivot("HIGH", -1, 131.22, "LH"), *shared]
    for history in (short, long):
        selected, violations, _ = _structure_suffix(history, "UP", 7, 1, None)
        assert [(p["kind"], p["price"]) for p in selected] == [(p["kind"], p["price"]) for p in shared]
        assert violations == 0


def test_downturn_starts_at_high_before_ll_lh():
    def pivot(kind, index, label):
        return {"kind": kind, "index": index, "classification": label}
    history = [pivot("HIGH", 0, ""), pivot("LOW", 1, ""),
               pivot("HIGH", 2, "HH"), pivot("LOW", 3, "LL"),
               pivot("HIGH", 4, "LH"), pivot("LOW", 5, "LL")]
    selected, violations, _ = _structure_suffix(history, "DOWN", 6, 1, None)
    assert selected[0]["index"] == 2
    assert violations == 0


@pytest.mark.parametrize("direction", ["UP", "DOWN"])
def test_parallel_discovery_forms_at_two_and_confirms_at_three(direction):
    candles, pivots = scenario(confirmed=True)
    if direction == "UP":
        candles = candles.assign(open=200-candles.open, close=200-candles.close,
                                 high=200-candles.low, low=200-candles.high)
        pivots = pivots.assign(price=200-pivots.price, kind=pivots.kind.map({"LOW": "HIGH", "HIGH": "LOW"}))
    diag = {}
    versions, history = run(candles, pivots, parallel_candidates=True, diagnostics=diag)
    confirming = next(v for v in versions if v.state == "CONFIRMED")
    forming = next(v for v in versions if v.state == "FORMING")
    assert forming.direction == confirming.direction == direction
    assert (forming.high_pivots_count, forming.low_pivots_count) == (2, 2)
    assert (confirming.high_pivots_count, confirming.low_pivots_count) == (3, 3)
    assert history.state.iloc[forming.formed_index] == "FORMING"
    assert sum(bool(row.get("selected")) for row in diag["candidates"]) == len(versions)


def test_confirmed_seed_pivots_and_geometry_are_preserved_on_timeout():
    candles, pivots = scenario(confirmed=True, spike=range(37, 44))
    diagnostics = {}
    versions, _ = run(candles, pivots, parallel_candidates=True, max_breakout_pending_bars=3,
                      diagnostics=diagnostics)
    earlier, _ = run(candles.iloc[:39], pivots, parallel_candidates=True, max_breakout_pending_bars=3)
    confirmed = [v for v in versions if v.state == "CONFIRMED"]
    finished = next(v for v in confirmed if v.completed_at_index is not None)
    previous = earlier[-1]
    assert finished.completed_at_index == 39
    assert finished.breakout_reason == "breakout_pending_limit"
    assert diagnostics["breakouts"][-1]["reason"] == "PENDING_LIMIT"
    for field in ("structure_start_index", "k_high", "b_high", "k_low", "b_low",
                  "upper_zone_half_width", "lower_zone_half_width", "high_pivots", "low_pivots"):
        assert getattr(previous, field) == getattr(finished, field)
    for older, newer in zip(confirmed, confirmed[1:]):
        if older.channel_id == newer.channel_id:
            assert older.structure_start_index == newer.structure_start_index
            for field in ("high_pivots", "low_pivots"):
                assert getattr(newer, field)[:len(getattr(older, field))] == getattr(older, field)


def test_parallel_search_enumerates_multiple_anchored_starts():
    from src.trend_channel import _structure_candidates

    pivots = [{"kind": "LOW" if i % 2 == 0 else "HIGH", "index": i,
               "classification": "HL" if i % 2 == 0 else "HH"} for i in range(8)]
    starts = [p[0][0]["index"] for p in _structure_candidates(pivots, "UP", 8, 1, None)]
    assert starts == [0, 2, 4]
