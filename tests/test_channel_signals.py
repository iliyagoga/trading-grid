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
    return validate_signal_config({"signal_mode": "REJECTION_INNER", "min_rejection_distance_atr": 0., **overrides})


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
