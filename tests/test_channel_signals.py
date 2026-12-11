from types import SimpleNamespace

import pandas as pd
import pytest

from src.channel_signals import detect_signals, evaluate_signals, validate_signal_config


def fixture(direction="UP", bars=None, states=None, version_change=None):
    bars = bars or [(105, 106, 104, 105)] * 8
    frame = pd.DataFrame(bars, columns=["open", "high", "low", "close"])
    frame["timestamp"] = pd.date_range("2026-01-01", periods=len(frame), freq="h", tz="UTC")
    state = states or ["CONFIRMED"] * len(frame)
    history = pd.DataFrame({"state": state, "version_id": [1] * len(frame),
                            "channel_id": [1] * len(frame), "valid": [True] * len(frame)})
    if version_change is not None:
        history.loc[version_change:, "version_id"] = 2
    upper, lower = (110., 100.) if direction == "UP" else (110., 100.)
    version = SimpleNamespace(version_id=1, channel_id=1, direction=direction,
                              k_high=0., b_high=upper, k_low=0., b_low=lower,
                              upper_zone_half_width=1., lower_zone_half_width=1.,
                              r2_high=.8, r2_low=.8)
    updated = SimpleNamespace(**{**vars(version), "version_id": 2, "b_high": 120., "b_low": 90.})
    return frame, history, [version, updated]


def config(**overrides):
    return validate_signal_config({"signal_mode": "REJECTION_INNER", "min_rejection_distance_atr": 0., "enable_trend_health_filter": False,
                                   "enable_adaptive_rearm": False, **overrides})


def test_long_same_candle_and_no_countertrend_short():
    bars = [(105, 106, 104, 105), (102, 105, 100, 104)] + [(105, 106, 104, 105)] * 6
    frame, history, versions = fixture(bars=bars)
    signals, events = detect_signals(frame, history, versions, config(), 2)
    assert len(signals) == 1 and signals[0]["signal_type"] == "LONG"
    assert signals[0]["touch_index"] == signals[0]["signal_index"] == 1
    assert [e["event"] for e in events[:2]] == ["TOUCH", "SIGNAL_GENERATED"]


def test_short_same_candle():
    bars = [(105, 106, 104, 105), (108, 110, 108, 107)] + [(105, 106, 104, 105)] * 6
    frame, history, versions = fixture(direction="DOWN", bars=bars)
    signals, _ = detect_signals(frame, history, versions, config(), 2)
    assert len(signals) == 1 and signals[0]["signal_type"] == "SHORT"


@pytest.mark.parametrize("state", ["SEARCHING", "FORMING", "BREAKOUT_PENDING", "COMPLETED"])
def test_no_signal_outside_confirmed(state):
    bars = [(105, 106, 104, 105), (102, 105, 100, 104)] + [(105, 106, 104, 105)] * 6
    frame, history, versions = fixture(bars=bars, states=[state] * 8)
    assert detect_signals(frame, history, versions, config(), 2)[0] == []


def test_touch_without_rejection_then_timeout():
    bars = [(105, 106, 104, 105), (102, 103, 100, 100.5)] + [(100.5, 102, 100, 100.5)] * 6
    frame, history, versions = fixture(bars=bars)
    signals, events = detect_signals(frame, history, versions,
                                      config(max_rejection_bars=1, require_directional_candle=False), 2)
    assert signals == []
    assert any(e.get("reason") == "TIMEOUT" for e in events)


def test_zone_breakout_cancels_before_rejection():
    bars = [(105, 106, 104, 105), (102, 105, 98, 98)] + [(105, 106, 104, 105)] * 6
    frame, history, versions = fixture(bars=bars)
    signals, events = detect_signals(frame, history, versions, config(), 2)
    assert signals == []
    assert any(e.get("reason") == "ZONE_BREAKOUT" for e in events)


def test_confirmed_channel_change_cancels_pending():
    bars = [(105, 106, 104, 105), (102, 103, 100, 100.5), (101, 105, 100, 104)] + [(105, 106, 104, 105)] * 5
    frame, history, versions = fixture(bars=bars, states=["CONFIRMED", "CONFIRMED", "BREAKOUT_PENDING"] + ["CONFIRMED"] * 5)
    signals, events = detect_signals(frame, history, versions, config(), 2)
    assert not signals
    assert any(e.get("reason") == "CHANNEL_NOT_CONFIRMED" for e in events)


def test_frozen_version_after_update_and_prefix_immutability():
    bars = [(105, 106, 104, 105), (102, 103, 100, 100.5), (101, 105, 100, 104)] + [(105, 106, 104, 105)] * 5
    frame, history, versions = fixture(bars=bars, version_change=2)
    signals, _ = detect_signals(frame, history, versions, config(), 2)
    assert len(signals) == 1 and signals[0]["channel_version_id"] == 1
    assert signals[0]["signal_index"] == 2
    prefix, _ = detect_signals(frame.iloc[:3], history.iloc[:3], versions, config(), 2)
    assert prefix == signals


def test_evaluation_only_future_candles_and_incomplete_horizon():
    bars = [(105, 106, 104, 105), (102, 105, 100, 104), (105, 110, 103, 109)]
    frame, history, versions = fixture(bars=bars)
    signals, _ = detect_signals(frame, history, versions, config(), 2)
    result = evaluate_signals(frame, signals, [1, 3])
    assert result.iloc[0].mfe == 6
    assert result.iloc[0].evaluated_candles == 1
    assert result.iloc[1].complete == False


def test_rearm_is_required_before_second_touch():
    bars = [(105, 106, 104, 105), (102, 105, 100, 104),
            (103, 105, 100, 104), (103, 105, 100, 104),
            (120, 121, 119, 120), (105, 106, 104, 105),
            (102, 105, 100, 104), (105, 106, 104, 105), (105, 106, 104, 105)]
    frame, history, versions = fixture(bars=bars)
    signals, _ = detect_signals(frame, history, versions, config(rearm_distance_atr=1), 2)
    assert [s["signal_index"] for s in signals] == [1, 6]


def test_pending_cancels_when_channel_id_changes():
    bars = [(105, 106, 104, 105), (102, 103, 100, 100.5),
            (101, 105, 100, 104)] + [(105, 106, 104, 105)] * 5
    frame, history, versions = fixture(bars=bars)
    history.loc[2:, "channel_id"] = 2
    signals, events = detect_signals(frame, history, versions, config(), 2)
    assert not signals
    assert any(e.get("reason") == "CHANNEL_CHANGED_OR_INVALID" for e in events)


def test_directional_filter_and_disabled_detector():
    bars = [(105, 106, 104, 105), (105, 106, 100, 104)] + [(105, 106, 104, 105)] * 6
    frame, history, versions = fixture(bars=bars)
    assert not detect_signals(frame, history, versions, config(), 2, calculation_end=2)[0]
    assert len(detect_signals(frame, history, versions, config(require_directional_candle=False), 2, calculation_end=2)[0]) == 1
    assert detect_signals(frame, history, versions, config(signal_enabled=False), 2) == ([], [])


@pytest.mark.parametrize("direction, reaction", [
    ("UP", (100, 103.5, 96, 103.5)),
    ("DOWN", (110, 114, 106.5, 106.5)),
])
def test_early_rejection_inside_wide_zone(direction, reaction):
    frame, history, versions = fixture(direction, bars=[(105, 106, 104, 105), reaction])
    for version in versions:
        version.upper_zone_half_width = version.lower_zone_half_width = 4
    for mode in ("REJECTION_MID", "REJECTION_CANDLE", "REJECTION_INNER"):
        signals, _ = detect_signals(frame, history, versions, config(signal_mode=mode), 2)
        assert bool(signals) == (mode != "REJECTION_INNER")
        if signals:
            assert signals[0]["signal_index"] == 1
            assert signals[0]["signal_type"] == ("LONG" if direction == "UP" else "SHORT")


def test_mid_waits_for_later_rejection_and_preserves_prefix():
    bars = [(105, 106, 104, 105), (101, 102, 99.5, 100), (100, 102, 99.5, 101.5)]
    frame, history, versions = fixture(bars=bars)
    versions[0].k_low = .25
    cfg = config(signal_mode="REJECTION_MID", allow_same_candle_rejection=False)
    before, events_before = detect_signals(frame.iloc[:2], history.iloc[:2], versions, cfg, 2)
    signals, events = detect_signals(frame, history, versions, cfg, 2)
    assert not before and [e["event"] for e in events_before] == ["TOUCH"]
    assert events[:1] == events_before
    assert signals[0]["confirmation_bars"] == 1
    assert signals[0]["entry_distance_atr"] == pytest.approx((101.5 - 100.5) / signals[0]["atr_at_signal"])


def test_mid_tolerance_and_return_from_outside():
    bars = [(105, 106, 104, 105), (101, 102, 100.25, 101.5)]
    frame, history, versions = fixture(bars=bars)
    cfg = config(signal_mode="REJECTION_MID", mid_touch_tolerance_atr=.1)
    assert detect_signals(frame, history, versions, cfg, 2)[0]
    assert not detect_signals(frame, history, versions, {**cfg, "mid_touch_tolerance_atr": 0}, 2)[1]
    frame.loc[1, "open"] = 98
    assert not detect_signals(frame, history, versions, cfg, 2)[1]


def test_candle_filters_and_late_entry_cancellation():
    frame, history, versions = fixture(bars=[(105, 106, 104, 105), (100, 105, 100, 104)])
    cfg = config(signal_mode="REJECTION_CANDLE")
    assert not detect_signals(frame, history, versions, cfg, 2)[0]
    cfg.update(min_shadow_to_range=None, min_shadow_to_body=None)
    assert detect_signals(frame, history, versions, cfg, 2)[0]
    cfg.update(enable_max_entry_distance=True, max_entry_distance_atr=.1)
    signals, events = detect_signals(frame, history, versions, cfg, 2)
    assert not signals and events[-1]["reason"] == "ENTRY_TOO_FAR"


@pytest.mark.parametrize("mode", ["REJECTION_INNER", "REJECTION_MID", "REJECTION_CANDLE"])
def test_new_version_only_available_on_following_bar(mode):
    frame, history, versions = fixture(bars=[(105, 106, 104, 105), (102, 105, 97, 104)],
                                       version_change=1)
    cfg = config(signal_mode=mode, cancel_on_zone_breakout=False, min_shadow_to_body=None)
    if mode == "REJECTION_CANDLE":
        versions[0].lower_zone_half_width = 4
    signals, events = detect_signals(frame, history, versions, cfg, 2)
    assert events[0]["version_id"] == 1
    assert signals[0]["channel_version_id"] == 1


@pytest.mark.parametrize("direction, labels", [("UP", ["HH", "HL"]), ("DOWN", ["LH", "LL"])])
def test_health_strong_structure_and_missing_bounce_data(direction, labels):
    from src.channel_signals import _atr
    from src.trend_health import assess_trend_health

    frame, history, versions = fixture(direction)
    versions[0].k_low = versions[0].k_high = .01 if direction == "UP" else -.01
    pivots = pd.DataFrame({"index": [0, 1], "confirmed_index": [1, 2], "classification": labels})
    cfg = config()
    health, bounces = assess_trend_health(frame, history, versions, pivots, _atr(frame, 2), cfg)
    assert health[2]["health_state"] == "HEALTHY"
    assert health[2]["structure_strength"] == 1
    assert health[2]["bounce_score"] is None
    assert not bounces


def test_health_deteriorates_only_after_adverse_pivots_confirm():
    from src.channel_signals import _atr
    from src.trend_health import assess_trend_health

    frame, history, versions = fixture()
    pivots = pd.DataFrame({"index": [0, 1, 2, 3], "confirmed_index": [1, 2, 4, 6],
                           "classification": ["HH", "HL", "LH", "LL"]})
    cfg = config(structure_weight=1, price_behavior_weight=0, geometry_weight=0, bounce_weight=0,
                 health_structure_lookback=3)
    health, _ = assess_trend_health(frame, history, versions, pivots, _atr(frame, 2), cfg)
    assert [health[i]["health_state"] for i in (3, 5, 6)] == ["HEALTHY", "WEAKENING", "CRITICAL"]
    for end in (2, 4, 5, 7):
        short, _ = assess_trend_health(frame.iloc[:end], history.iloc[:end], versions, pivots,
                                       _atr(frame.iloc[:end], 2), cfg)
        assert short == {i: row for i, row in health.items() if i < end}


def test_health_resolves_failed_and_successful_reactions_without_future_data():
    from src.channel_signals import _atr
    from src.trend_health import assess_trend_health

    bars = [(105, 106, 104, 105), (102, 103, 100, 101), (100, 101, 98, 98),
            (102, 105, 101, 104), (102, 103, 100, 101), (100, 101, 98, 98),
            (104, 106, 102, 104), (102, 104, 100, 101), (102, 105, 102, 104)]
    frame, history, versions = fixture(bars=bars)
    cfg = config(health_touch_lookback=2)
    health, bounces = assess_trend_health(frame, history, versions, None, _atr(frame, 2), cfg)
    assert health[1]["structure_score"] is None and health[4]["bounce_score"] is None
    assert [(b["touch_index"], b["resolved_index"], b["result"]) for b in bounces] == [
        (1, 2, "FAILED"), (4, 5, "FAILED"), (7, 8, "SUCCESS"),
    ]
    assert health[5]["bounce_score"] == 0 and health[8]["bounce_score"] == .5
    assert bounces[-1]["depth_fraction"] > .25 and bounces[-1]["bars_since_previous_touch"] == 3


@pytest.mark.parametrize("health_on", [False, True])
@pytest.mark.parametrize("rearm_on", [False, True])
def test_filter_switches_are_independent_and_health_cancels_pending(health_on, rearm_on):
    bars = [(105, 106, 104, 105), (102, 103, 100, 100.5), (101, 105, 100, 104)]
    frame, history, versions = fixture(bars=bars)
    cfg = config(enable_trend_health_filter=health_on, enable_adaptive_rearm=rearm_on)
    health = {1: {"health_state": "HEALTHY"}, 2: {"health_state": "WEAKENING"}}
    signals, events = detect_signals(frame, history, versions, cfg, 2, health=health)
    assert bool(signals) == (not health_on)
    assert any(e.get("reason") == "TREND_HEALTH_FAILED" for e in events) == health_on


def test_adaptive_rearm_needs_price_movement_and_a_later_correction():
    bars = [(105, 106, 104, 105), (102, 105, 100, 104),
            (104, 105, 99, 104), (104, 105, 98, 104),
            (103, 109, 98, 108), (100, 105, 98, 104)]
    frame, history, versions = fixture(bars=bars, version_change=2)
    versions[1].b_low, versions[1].b_high = 98., 110.
    cfg = config(enable_adaptive_rearm=True, min_bars_between_signals=2, rearm_mode="CHANNEL_WIDTH")
    signals, events = detect_signals(frame, history, versions, cfg, 2)
    assert [s["signal_index"] for s in signals] == [1, 5]
    assert signals[0]["rearm_required_distance"] == pytest.approx(2.4)
    assert [e["index"] for e in events if e["event"] == "REARM_READY"] == [4]
    assert all(e["version_id"] == 1 for e in events if e["event"] == "REARM_WAIT")
    for end in range(2, len(frame)):
        short = detect_signals(frame.iloc[:end], history.iloc[:end], versions, cfg, 2)
        assert short == ([s for s in signals if s["signal_index"] < end], [e for e in events if e["index"] < end])


@pytest.mark.parametrize("mode, expected", [("ATR", 2), ("CHANNEL_WIDTH", 3), ("HYBRID", 3)])
def test_rearm_distance_modes_and_invalid_width(mode, expected):
    from src.channel_signals import rearm_distance

    cfg = config(enable_adaptive_rearm=True, rearm_mode=mode)
    assert rearm_distance(10, 2, cfg) == expected
    assert rearm_distance(0, 2, cfg) is None


def test_forming_signal_requires_opt_in_and_keeps_version_metadata():
    frame, history, versions = fixture(bars=[(105, 106, 104, 105), (102, 105, 100, 104)],
                                       states=["FORMING", "FORMING"])
    versions[0].structure_start_index = 0
    versions[0].high_pivots_count = versions[0].low_pivots_count = 2
    assert not detect_signals(frame, history, versions, config(), 2)[0]
    cfg = config(signal_allowed_states=["FORMING"], enable_trend_health_filter=True,
                 allowed_forming_health_states=["WEAKENING"])
    signals, _ = detect_signals(frame, history, versions, cfg, 2, health={1: {"health_state": "WEAKENING"}})
    assert len(signals) == 1
    assert signals[0]["channel_state_at_signal"] == "FORMING"
    assert signals[0]["high_pivots_count"] == 2 and signals[0]["channel_age_bars"] == 1


def test_replacing_preliminary_seed_cancels_pending_signal():
    frame, history, versions = fixture(bars=[(105, 106, 104, 105), (102, 103, 100, 100.5),
                                             (101, 105, 100, 104)],
                                       states=["FORMING"] * 3, version_change=2)
    versions[0].structure_start_index = 0
    versions[1].structure_start_index = 1
    cfg = config(signal_allowed_states=["FORMING", "CONFIRMED"])
    signals, events = detect_signals(frame, history, versions, cfg, 2)
    assert not signals
    assert events[-1]["reason"] == "FORMING_CANDIDATE_REPLACED"
