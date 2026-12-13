"""How does the W2 floor actually scale, and what is it made of?

Three questions, all cheap because no simulation is involved
------------------------------------------------------------
1. **Rate.**  Two independent samples of size n from the *same* cloud have
   W2 > 0. The statistics literature gives two candidate exponents for d = 3
   and squared cost: n^{-2/3} (the p < d/2 branch, which the repository's
   NOISE_FLOOR_THEORY.md uses) and n^{-1/2} (the p > d/2 branch, which is the
   one that applies to p = 2, d = 3). We measure the exponent directly by
   resampling a stored 100k cloud, so no physical simulation is needed.

2. **Composition.**  The floor measured between two *replicate simulations*
   contains three different things:
       counting  -- two finite samples of the same law differ by counting noise
       shape     -- plus the fluctuation of everything the sample gets wrong
                    beyond its first two moments
       physics   -- the two simulations had different Brownian paths
   A split-half resampling of a *single* cloud gives counting+shape. Comparing
   that with the stored replicate floor isolates the physics part.

3. **Gaussian benchmark.**  If the cloud were Gaussian, W2^2 between two fitted
   Gaussians has a closed form. Computing it for the same n says how much of
   the floor is a pure moment effect and how much is non-Gaussian structure.

Everything here is CPU-only exact OT (POT network simplex) on subsamples of a
cloud that is already on disk. No GPU is touched, so a running data-generation
job is unaffected.

Usage:
    python scripts/floor_rate_check.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "results" / "fullscale" / "data" / "full"
OUT = ROOT / "results" / "fullscale" / "floor_rate"

# easy corner and hard corner, both already regenerated on disk
CELLS = ["s00_m00", "s00_m09"]
# subsample sizes; 3000 is the size used by the particle-level ratio studies
SIZES = [500, 1000, 2000, 3000, 4000]
# the stored replicate floor (results/fullscale/particle_metric) is at m = 3000
FLOOR_SIZE = 3000


def exact_w2_sq(a: np.ndarray, b: np.ndarray) -> float:
    import ot
    from scipy.spatial.distance import cdist

    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    cost = cdist(a, b, metric="sqeuclidean")
    n = len(a)
    w = np.full(n, 1.0 / n)
    value, info = ot.emd2(w, w, cost, log=True, numItermax=5_000_000)
    if int(info.get("result_code", -1)) != 1:
        raise RuntimeError(f"OT failed: {info.get('warning')}")
    return float(max(value, 0.0))


def gaussian_w2_sq(m1, s1, m2, s2) -> float:
    """Exact squared W2 between two Gaussians."""
    diff = m1 - m2
    d = diff @ diff
    # symmetric square root of s1
    vals, vecs = np.linalg.eigh(s1)
    vals = np.clip(vals, 0.0, None)
    s1_half = (vecs * np.sqrt(vals)) @ vecs.T
    mid = s1_half @ s2 @ s1_half
    vals2, vecs2 = np.linalg.eigh(mid)
    mid_half = (vecs2 * np.sqrt(np.clip(vals2, 0.0, None))) @ vecs2.T
    tr = np.trace(s1) + np.trace(s2) - 2.0 * np.trace(mid_half)
    return float(max(d + tr, 0.0))


def gaussian_moment_floor(points: np.ndarray, n: int, trials: int, rng) -> float:
    """E W2^2 between two *fitted* Gaussians, each fitted to n draws.

    The draws come from the Gaussian with the cloud's own mean and covariance,
    so this is the part of the floor that first and second moments alone would
    produce at this sample size.
    """
    mean = points.mean(0)
    cov = np.cov(points, rowvar=False)
    chol = np.linalg.cholesky(cov)
    total = 0.0
    for _ in range(trials):
        a = rng.standard_normal((n, 3)) @ chol.T + mean
        b = rng.standard_normal((n, 3)) @ chol.T + mean
        total += gaussian_w2_sq(a.mean(0), np.cov(a, rowvar=False),
                                b.mean(0), np.cov(b, rowvar=False))
    return math.sqrt(total / trials)


def fit_exponent(sizes, values) -> dict:
    x = np.log(np.asarray(sizes, dtype=float))
    y = np.log(np.asarray(values, dtype=float))
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return {"intercept": float(coef[0]), "exponent": float(coef[1])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261213)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda t: print(f"[{time.strftime('%H:%M:%S')}] {t}", flush=True)

    stored = json.loads((ROOT / "results" / "fullscale" / "particle_metric"
                         / "particle_floor_full.json").read_text(encoding="utf-8"))
    stored_floor = {row["key"]: row["floor_mean"] for row in stored["rows"]}

    report = {"pairs": a.pairs, "trials": a.trials, "cells": []}
    for key in CELLS:
        path = DATA / "clouds" / f"{key}.npz"
        if not path.is_file():
            log(f"{key}: missing, skipped")
            continue
        with np.load(path, allow_pickle=False) as payload:
            meta = json.loads(payload["meta"].item())
            cloud = payload["reference"].astype(np.float64)
        log(f"=== {key}  sigma={meta['sigma']:g} mu={meta['mu']:g}  N={len(cloud)} ===")

        rng = np.random.default_rng(a.seed)
        rows = []
        for n in SIZES:
            values, gauss = [], []
            for _ in range(a.pairs):
                idx = rng.choice(len(cloud), size=2 * n, replace=False)
                left, right = cloud[idx[:n]], cloud[idx[n:]]
                values.append(math.sqrt(exact_w2_sq(left, right)))
            for _ in range(a.pairs):
                gauss.append(gaussian_moment_floor(cloud, n, a.trials, rng))
            row = {"n": n,
                   "resample_w2": float(np.mean(values)),
                   "resample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                   "gaussian_w2": float(np.mean(gauss))}
            rows.append(row)
            log(f"  n={n:5d}  resample {row['resample_w2']:.5f} "
                f"(sd {row['resample_sd']:.5f})   gaussian {row['gaussian_w2']:.5f}")

        res_fit = fit_exponent([r["n"] for r in rows], [r["resample_w2"] for r in rows])
        gau_fit = fit_exponent([r["n"] for r in rows], [r["gaussian_w2"] for r in rows])
        log(f"  exponent: resample {res_fit['exponent']:+.3f}   "
            f"gaussian {gau_fit['exponent']:+.3f}")
        log(f"  candidates: -0.25 (p>d/2 branch, p=2 d=3)   -0.333 (p<d/2 branch)")

        at_floor = next(r for r in rows if r["n"] == FLOOR_SIZE)
        total = stored_floor.get(key)
        entry = {
            "key": key, "sigma": meta["sigma"], "mu": meta["mu"], "n_particles": len(cloud),
            "rows": rows, "fit_resample": res_fit, "fit_gaussian": gau_fit,
            "floor_total_at_3000": total,
            "floor_resample_at_3000": at_floor["resample_w2"],
            "floor_gaussian_at_3000": at_floor["gaussian_w2"],
        }
        if total:
            # NOTE: this comparison is only a magnitude check, not a decomposition.
            # The stored floor is measured with *paired* particle indices between two
            # simulations that share one initial cloud, i.e. particle i in one cloud and
            # particle i in the other are images of the same initial particle. The
            # resampling floor here deliberately throws that correspondence away.
            # The two are therefore different quantities; see floor_convention_check.py.
            entry["ratio_resample_over_stored"] = at_floor["resample_w2"] / total
            entry["share_gaussian_of_resample"] = ((at_floor["gaussian_w2"]
                                                    / at_floor["resample_w2"]) ** 2)
            log(f"  stored (paired-index, same X0) floor at m={FLOOR_SIZE}: {total:.5f}")
            log(f"    unpaired resampling floor             {at_floor['resample_w2']:.5f} "
                f"({entry['ratio_resample_over_stored']:.2f}x the stored one)")
            log(f"    Gaussian-moment part of that          {at_floor['gaussian_w2']:.5f} "
                f"({100 * entry['share_gaussian_of_resample']:.0f}% of its variance)")
        report["cells"].append(entry)

    # how many particles to halve the floor, under each candidate exponent
    table = {}
    for e in (-0.25, -1.0 / 3.0):
        table[f"{e:.4f}"] = float(2 ** (-1.0 / e))
    report["particles_to_halve_floor"] = table
    print("\nparticles needed to halve the floor:")
    for e, factor in table.items():
        print(f"  exponent {e}: {factor:.1f}x")

    (OUT / "floor_rate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT / 'floor_rate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
