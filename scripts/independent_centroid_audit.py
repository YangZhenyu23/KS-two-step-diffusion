"""Read-only, post-hoc checks for docs/jcp/PEER_REVIEW_CODEX.md (NumPy only).

Run from the project root with python scripts/independent_centroid_audit.py.
Uses archived scalar quantities. No neural training, particle simulation or OT solve.
"""

import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results" / "fullscale"
T = 0.02


def load(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def column(rows, key):
    return np.array([float(row[key]) for row in rows])


def select(rows, **filters):
    return [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]


def design(rows):
    s = T * column(rows, "sigma")
    mu = column(rows, "mu")
    eta = mu / (5 + mu)
    return np.column_stack((np.ones_like(s), s, s**2, eta, s*eta, s**2*eta))


def anchor(rows, steps, order=64):
    """Population c_x for the discrete shear-first solver with chi=0, R0=1."""
    # v = sqrt(1 - y0^2 - z0^2) has density 3 v^2 on [0,1].
    nodes, weights = np.polynomial.legendre.leggauss(order)
    v = (nodes + 1) / 2
    times = T * np.arange(steps) / steps
    d = 1 + 4 * column(rows, "mu")[:, None, None] * times[None, :, None]
    residence = (np.exp(-(1 - v**2) / d) / d) @ (1.5 * weights * v**2)
    return T * column(rows, "sigma") * residence.mean(axis=1)


def fit(train, steps, residual):
    x = design(train)
    y = column(train, f"c{steps}_x")
    if residual:
        y -= anchor(train, steps)
    penalty = 1e-3 * np.diag([0, 1, 1, 1, 1, 1])
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def audit_particles(scores):
    arms = ["direct", "cal_b4", "cal_b16", "cal_b4_quad", "cal_b16_quad"]
    for metric, count in [("particle", 162), ("hist16", 54)]:
        rows = select(scores, dt="quarter", region="corner", metric=metric)
        assert len(rows) == count
        print(metric, "joint, 16 steps. Order:", *arms)
        matrix = np.column_stack([column(rows, arm) for arm in arms])
        print("mean", matrix.mean(axis=0))
        print("gains vs MF (%)", 100 * (1 - matrix.mean(axis=0) / matrix[:, 0].mean()))
        seeds = np.array([matrix[column(rows, "seed") == s].mean(axis=0)
                          for s in (88, 89, 90)])
        print("gains by seed (%)", 100 * (1 - seeds / seeds[:, :1]))
        for baseline, method in [(0, 1), (0, 2), (1, 2)]:
            diff = seeds[:, baseline] - seeds[:, method]
            print(arms[baseline], "minus", arms[method], "delta, 2SE",
                  diff.mean(), 2 * diff.std(ddof=1) / np.sqrt(len(seeds)))
        cells = [select(rows, key=k) for k in sorted({r["key"] for r in rows})]
        assert len(cells) == 9 and all(len(a) == count // 9 for a in cells)
        print("B16 vs MF cell wins", sum(
            column(a, "cal_b16").mean() < column(a, "direct").mean() for a in cells
        ))
        if metric == "particle":
            print("B16 vs B4 paired draw wins", np.sum(matrix[:, 2] < matrix[:, 1]))
            omitted = seeds[1:].mean(axis=0)
            print("B4 vs MF gain excluding seed 88 (%)", 100 * (1 - omitted[1]/omitted[0]))
            for arm in ["cal_b4", "cal_b16"]:
                c = column(rows, arm + "_center_sq")
                r = column(rows, arm + "_scale_opt_sq")
                total = column(rows, arm)**2
                np.testing.assert_allclose(total, column(rows, "optimal")**2 + c + r,
                                           atol=1e-8, rtol=0)
                print(arm, "centroid, scale, centroid/gap, centroid/total",
                      c.mean(), r.mean(), c.mean()/(c+r).mean(), c.mean()/total.mean())


def audit_centroids(train, refs, scores):
    assert len(train) == 45 and len(refs) == 36
    def pairs(rows):
        return set(zip(column(rows, "sigma"), column(rows, "mu")))
    assert len(pairs(train)) == 45 and len(pairs(refs)) == 18
    assert pairs(train).isdisjoint(pairs(refs))
    for level in (4, 16):
        np.testing.assert_allclose(anchor(train + refs, level, 32),
                                   anchor(train + refs, level, 64), rtol=0, atol=1e-12)
    for region in ("sigma_extrap", "corner"):
        a = select(refs, region=region)
        assert len(a) == 18 and len(pairs(a)) == 9
        x = design(a)
        target = column(a, "quarter_cx")
        e4 = x @ fit(train, 4, False) - column(a, "coarse_cx")
        shift = column(a, "coarse_cx") - target
        print(region, "B4 full-cloud axial MSE: initial, interaction, shift, total",
              np.mean(e4**2), 2*np.mean(e4*shift), np.mean(shift**2), np.mean((e4+shift)**2))
        for level in (4, 16):
            err = x @ fit(train, level, False) - target
            for r, expected in zip(a, err):
                block = select(scores, key=r["key"], rep=r["rep"], dt="quarter", metric="hist16")
                assert len(block) == 3
                np.testing.assert_allclose(column(block, f"cal_b{level}_dx"), expected,
                                           atol=2e-6, rtol=0)
        baseline = x @ fit(train, 16, False) - target
        for label, pred in [
            ("B4", x @ fit(train, 4, False)),
            ("B16", baseline + target),
            ("free 16", anchor(a, 16)),
            ("free 16 + residual 4", anchor(a, 16) + x @ fit(train, 4, True)),
            ("free 16 + residual 16", anchor(a, 16) + x @ fit(train, 16, True)),
        ]:
            error = pred - target
            # Exact difference in full empirical W2^2 for pure axial translation.
            delta = baseline**2 - error**2
            print(region, label, "axial RMSE, bias, mean squared OT reduction vs B16, wins",
                  np.sqrt(np.mean(error**2)), error.mean(), delta.mean(), np.sum(delta > 0))


if __name__ == "__main__":
    data = load("round6_v1/multifidelity/detail.csv")
    audit_particles(data)
    audit_centroids(load("round6_v1/training_moments.csv"),
                    load("round4_v1/references.csv"), data)
