"""Two-parameter convex regularized regression with constraints inside the fit."""
from __future__ import annotations

import numpy as np


def stable_fit(pivots: list[dict], decay: float, previous: tuple[float, float] | None,
               start: int, previous_update: int, atr: float, stability_lambda: float,
               anchor_count: int, anchor_weight_start: float, anchor_weight_end: float,
               enable_constraints: bool, max_origin_shift_atr: float,
               max_historical_shift_atr: float, max_slope_change_atr: float | None) -> dict:
    """Return slope/intercept and diagnostics. Constraints are solved in the WLS objective."""
    x = np.asarray([p["index"] for p in pivots], dtype=float)
    y = np.asarray([p["price"] for p in pivots], dtype=float)
    w = np.asarray([decay ** (len(pivots) - 1 - i) for i in range(len(pivots))], dtype=float)
    span = max(1.0, float(previous_update - start))
    z = (x - start) / span
    design = np.column_stack((np.ones(len(x)), z))
    hessian = design.T @ (w[:, None] * design) / w.sum()
    rhs = design.T @ (w * y) / w.sum()
    anchor_indices = np.linspace(start, previous_update, anchor_count)
    anchor_weights = np.linspace(anchor_weight_start, anchor_weight_end, anchor_count)
    anchor_z = (anchor_indices - start) / span
    anchor_design = np.column_stack((np.ones(anchor_count), anchor_z))
    old_values = None
    if previous is not None:
        old_values = previous[0] * anchor_indices + previous[1]
        if stability_lambda:
            hessian = hessian + stability_lambda * (anchor_design.T @ (anchor_weights[:, None] * anchor_design)) / anchor_weights.sum()
            rhs = rhs + stability_lambda * (anchor_design.T @ (anchor_weights * old_values)) / anchor_weights.sum()
    optimum = np.linalg.solve(hessian, rhs)
    constraints = []
    if previous is not None and enable_constraints:
        atr_scale = atr if np.isfinite(atr) and atr > 0 else None
        if atr_scale is None:
            raise ValueError("ATR must be available for geometry constraints")
        old_origin = previous[0] * start + previous[1]
        old_slope_span = previous[0] * span
        def bounded(a, center, limit):
            constraints.append((a, center + limit))
            constraints.append((-a, -center + limit))
        bounded(np.array([1.0, 0.0]), old_origin, max_origin_shift_atr * atr_scale)
        # The difference between two lines is affine, so endpoint bounds cover every anchor.
        for row, old in zip(anchor_design[[0, -1]], old_values[[0, -1]]):
            bounded(row, old, max_historical_shift_atr * atr_scale)
        if max_slope_change_atr is not None:
            bounded(np.array([0.0, 1.0]), old_slope_span, max_slope_change_atr * atr_scale)
    def feasible(theta):
        return all(float(a @ theta) <= bound + 1e-8 for a, bound in constraints)
    candidates = [optimum]
    inverse = np.linalg.inv(hessian)
    for a, bound in constraints:
        v = inverse @ a
        candidates.append(optimum - v * ((a @ optimum - bound) / (a @ v)))
    for first in range(len(constraints)):
        for second in range(first + 1, len(constraints)):
            a = np.vstack((constraints[first][0], constraints[second][0]))
            if abs(np.linalg.det(a)) > 1e-10:
                candidates.append(np.linalg.solve(a, [constraints[first][1], constraints[second][1]]))
    valid = [theta for theta in candidates if feasible(theta)]
    if not valid:
        raise ValueError("geometry constraints have no feasible solution")
    theta = min(valid, key=lambda value: float((value - optimum) @ hessian @ (value - optimum)))
    slope = float(theta[1] / span)
    intercept = float(theta[0] - slope * start)
    residuals = y - (slope * x + intercept)
    sse = float(np.sum(residuals ** 2))
    weighted_sse = float(np.sum(w * residuals ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    weighted_mean = float(np.average(y, weights=w))
    weighted_total = float(np.sum(w * (y - weighted_mean) ** 2))
    r2 = None if len(x) == 2 else 1 - sse / total if total > 1e-12 else 1.0 if sse < 1e-12 else 0.0
    weighted_r2 = None if len(x) == 2 else 1 - weighted_sse / weighted_total if weighted_total > 1e-12 else 1.0 if weighted_sse < 1e-12 else 0.0
    shifts = (slope - previous[0]) * anchor_indices + intercept - previous[1] if previous is not None else np.zeros(anchor_count)
    scale = atr if np.isfinite(atr) and atr > 0 else None
    return {"slope": slope, "intercept": intercept, "r2": r2, "weighted_r2": weighted_r2,
            "rmse": float(np.sqrt(sse / len(x))), "count": len(x), "weights": w.tolist(),
            "data_loss": weighted_sse / w.sum(),
            "stability_loss": float(np.average(shifts ** 2, weights=anchor_weights)) if previous is not None else 0.0,
            "anchor_indices": anchor_indices.tolist() if previous is not None else [],
            "anchor_weights": anchor_weights.tolist() if previous is not None else [],
            "slope_change": slope - previous[0] if previous is not None else 0.0,
            "slope_change_atr": float((slope - previous[0]) * span / scale) if previous is not None and scale else None,
            "origin_shift_atr": float(shifts[0] / scale) if previous is not None and scale else None,
            "end_shift_atr": float(shifts[-1] / scale) if previous is not None and scale else None,
            "mean_historical_shift_atr": float(np.mean(np.abs(shifts)) / scale) if previous is not None and scale else None,
            "max_historical_shift_atr": float(np.max(np.abs(shifts)) / scale) if previous is not None and scale else None}
