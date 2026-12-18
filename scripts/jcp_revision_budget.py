"""Read-only diagnostics and machine-time estimates for the JCP revision.

Run python scripts/jcp_revision_budget.py from the project root. This uses only
NumPy and the two archived moment tables. It does not launch the proposed jobs.
"""

import argparse
import json

import numpy as np

if __package__:
    from . import independent_centroid_audit as audit
else:
    import independent_centroid_audit as audit


GRID = {(s, m) for s in (173, 207) for m in (0.55, 1.85, 3.7, 4.8, 8.9, 13.6)}
SUBSET = {(207, 1.85), (173, 8.9), (207, 13.6)}


def diagnostics():
    train = audit.load("round6_v1/training_moments.csv")
    test = audit.select(audit.load("round4_v1/references.csv"), region="corner")
    with (audit.ROOT / "round2_v1/plan.json").open(encoding="utf-8") as f:
        plan = json.load(f)
    prior = {(float(r["sigma"]), float(r["mu"])) for r in train + plan["design"]}
    assert not GRID.intersection(prior) and SUBSET.issubset(GRID)
    assert len(train) == 45 and len(test) == 18
    x, z = audit.design(train), audit.design(test)
    j = np.diag([0, 1, 1, 1, 1, 1])
    print("rank(Phi), cond2(Phi.T Phi + .001 J):",
          np.linalg.matrix_rank(x), np.linalg.cond(x.T @ x + 1e-3*j))
    ref = audit.column(test, "quarter_cx")
    for steps in (4, 16):
        for residual in (False, True):
            y = audit.column(train, f"c{steps}_x")
            offset = 0.
            if residual:
                y -= audit.anchor(train, steps)
                offset = audit.anchor(test, 16)
            for penalty in (0., 1e-5, 1e-3, 1e-2):
                rmse = []
                for drop in range(-1, len(train)):
                    keep = np.arange(len(train)) != drop
                    a = x[keep]
                    b = np.linalg.solve(a.T @ a + penalty*j, a.T @ y[keep])
                    rmse.append(float(np.sqrt(np.mean((z @ b + offset - ref)**2))))
                high = train[int(np.argmax(rmse[1:]))]["key"]
                print(f"L={steps:2} anchor={int(residual)} lambda={penalty:.5g}: "
                      f"full={rmse[0]:.6f}, delete-one range="
                      f"[{min(rmse[1:]):.6f},{max(rmse[1:]):.6f}], max drops {high}")
    d1, d2 = (audit.column(test, k).mean() for k in ("cf_dx", "fq_dx"))
    print(f"Apparent order from mean axial shifts={np.log2(d1/d2):.4f}, "
          f"predicted 16->32 shift under order one={d2/2:.6f}")


def timing(low, high):
    paths = 2 * len(GRID)
    subset = 2 * len(SUBSET)
    jobs = {
        "New grid, 16 steps": paths*16,
        "Add paired 4 steps": paths*4,
        "Add subset 8 + 32 steps": subset*(8 + 32),
        "Add subset reverse order 4 + 8 + 16": subset*(4 + 8 + 16),
    }
    optional = {
        "Old joint-only replay (16 steps)": 9*2*16,
        "Old high-shear replay incl. joint (16 steps)": 18*2*16,
        "Train moments only at 32 steps": 45*32,
        "Full old 32-step grid incl. 45 training cells": (45 + 18*2)*32,
    }
    print("\nGPU only, excluding CPU evaluation and offline setup")
    for name, steps in [*jobs.items(), ("Recommended total", sum(jobs.values())),
                        *optional.items()]:
        print(f"{name}: {steps} IPM steps -> {steps*low/3600:.2f}-{steps*high/3600:.2f} h")
    cases = 2*paths + 2*subset
    print(f"Forward reference clouds={cases}, normalized particle solves="
          f"{cases*5*3}, histogram solves with 8 arms={cases*5*8}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--low", type=float, default=19.5, help="seconds per IPM step")
    parser.add_argument("--high", type=float, default=24., help="seconds per IPM step")
    args = parser.parse_args()
    if not 0 < args.low <= args.high:
        parser.error("expected 0 < low <= high")
    diagnostics()
    timing(args.low, args.high)
