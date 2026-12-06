import pytest

from src.stable_regression import stable_fit
from src.trend_channel import fit_regression


POINTS = [{"index": i, "price": p} for i, p in ((0, 100), (5, 105), (10, 112), (15, 123))]


def fitted(previous=(1.0, 100.0), stability_lambda=1.0, constraints=True, origin=.5, history=1.0, slope=None):
    return stable_fit(POINTS, .9, previous, 0, 10, 2.0, stability_lambda,
                      30, 2.0, .5, constraints, origin, history, slope)


def test_zero_penalty_and_disabled_constraints_equals_wls():
    ordinary = fit_regression(POINTS, .9)
    stable = fitted(stability_lambda=0, constraints=False)
    assert stable["slope"] == pytest.approx(ordinary["slope"])
    assert stable["intercept"] == pytest.approx(ordinary["intercept"])
    assert stable["weights"] == ordinary["weights"]


def test_regularization_and_constraints_stabilize_historical_line():
    unconstrained = fitted(stability_lambda=0, constraints=False)
    stable = fitted()
    assert stable["max_historical_shift_atr"] <= 1 + 1e-8
    assert abs(stable["origin_shift_atr"]) <= .5 + 1e-8
    assert stable["max_historical_shift_atr"] < unconstrained["max_historical_shift_atr"]
    assert stable["anchor_weights"][0] > stable["anchor_weights"][-1]
    assert len(stable["anchor_indices"]) == 30


def test_slope_limit_is_part_of_fit():
    stable = fitted(slope=.2)
    assert abs(stable["slope_change"] * 10 / 2) <= .2 + 1e-8


def test_initial_channel_is_unregularized():
    initial = stable_fit(POINTS, .9, None, 0, 10, 2, 1, 30, 2, .5, True, .5, 1, None)
    ordinary = fit_regression(POINTS, .9)
    assert initial["slope"] == pytest.approx(ordinary["slope"])
    assert initial["intercept"] == pytest.approx(ordinary["intercept"])
