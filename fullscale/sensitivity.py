"""Sensitivity design and the pre-registered 2-SE decision.

The training set is 40 cells on the 20 by 10 grid. A cell's score is the
rate at which the reference cloud moves, in 16-bin histogram W2, per unit
step in the normalised (log-index) coordinates

    u = i / 19,   v = j / 9.

Those are the same coordinates as the Latin-hypercube spacing. The minimum
spacing 0.1053 is the published LHS-40 minimum distance.

Selection walks the cells from the largest rate to the smallest and keeps a
cell when it is at least 0.1053 from every cell already kept. The rule is
deterministic: ties break by smaller i, then smaller j.

The decision compares the sensitivity design (A) with the Latin hypercube (B)
on the common held-out cells. With three seeds,

    delta = mean(B) - mean(A)
    s_pool = sqrt( (s_A^2 + s_B^2) / 2 )     sample standard deviations
    SE = s_pool * sqrt(2/3)

A passes when delta > 2 SE. A positive delta means A has the lower error.
"""
from __future__ import annotations

import math

import numpy as np

from .grid import MU_GRID, SIGMA_GRID

N_SIGMA = len(SIGMA_GRID)
N_MU = len(MU_GRID)
MIN_SPACING = 0.1053
N_TRAIN = 40
SEEDS = (88, 89, 90)
MF_UPDATES_PER_CELL = 32_000
DP_UPDATES_PER_CELL = 2_000
LHS_SEED = 20261107


def uv(i: int, j: int) -> np.ndarray:
    return np.array([i / (N_SIGMA - 1), j / (N_MU - 1)], dtype=np.float64)


def parameter_distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    return float(np.linalg.norm(uv(*a) - uv(*b)))


def min_spacing(points: list[tuple[int, int]]) -> float:
    if len(points) < 2:
        return math.inf
    best = math.inf
    for n, a in enumerate(points):
        for b in points[n + 1:]:
            best = min(best, parameter_distance(a, b))
    return best


def select_by_sensitivity(
    scores: dict[tuple[int, int], float],
    *,
    n_points: int = N_TRAIN,
    min_spacing_required: float = MIN_SPACING,
) -> list[tuple[int, int]]:
    """Greedy highest-score design with a hard spacing constraint."""
    order = sorted(scores, key=lambda p: (-float(scores[p]), p[0], p[1]))
    chosen: list[tuple[int, int]] = []
    for point in order:
        if all(parameter_distance(point, kept) >= min_spacing_required - 1e-12
               for kept in chosen):
            chosen.append(point)
        if len(chosen) == n_points:
            break
    return chosen


def common_held_out(designs: dict[str, list[tuple[int, int]]]) -> list[tuple[int, int]]:
    """Cells that no design trains on."""
    used = {point for points in designs.values() for point in points}
    return [(i, j) for i in range(N_SIGMA) for j in range(N_MU) if (i, j) not in used]


def two_se_decision(sensitivity_w2: list[float], lhs_w2: list[float]) -> dict:
    """Pre-registered comparison. Positive delta means sensitivity has lower W2."""
    a = np.asarray(sensitivity_w2, dtype=np.float64)
    b = np.asarray(lhs_w2, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        raise ValueError("each arm needs at least two seeds to estimate a standard deviation")
    if a.size != b.size:
        raise ValueError("the two arms must use the same number of seeds")
    delta = float(b.mean() - a.mean())
    s_pool = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0))
    se = s_pool * math.sqrt(2.0 / a.size)
    return {
        "n_seeds": int(a.size),
        "mean_sensitivity": float(a.mean()),
        "mean_lhs": float(b.mean()),
        "delta": delta,
        "s_pool": s_pool,
        "se": se,
        "threshold": 2.0 * se,
        "passed": bool(delta > 2.0 * se),
    }
