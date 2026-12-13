"""Four rulers, one pair of clouds: which metric has the smallest floor?

The floor is not a property of the data alone -- it is a property of the
*measurement*. Two independent samples of the same law are at distance

    exact particle W2        ~ m^{-1/3}   (d = 3, squared cost, nonparametric)
    Gaussian-smoothed W2     ~ m^{-1/2}   (Nietert, Goldfeld & Shao 2021)
    debiased Sinkhorn         ~ m^{-1/2}  (Genevay et al. 2019; self-distance removed)
    sliced W2                ~ m^{-1}     (1-D projections, exact sort per direction)

so the same two clouds can look "far apart" or "identical" depending on the ruler.
This script puts the four on the same footing: for each ruler it reports

    plug_in   the model scored against the reference
    floor     two disjoint halves of the reference scored against each other
    share     floor^2 / plug_in^2, i.e. how much of the reported squared
              distance is measurement artefact rather than model error

and the wall-clock cost of one solve, because a ruler that is ten times more
precise but a hundred times slower is not automatically the better ruler.

Fairness notes
--------------
* Every ruler sees exactly the same particles: one 3-block split per draw, and
  the model block is never reused as a reference block.
* The smoothed ruler adds N(0, h^2 I) to each particle. That is a draw from the
  convolution of the empirical measure with a Gaussian kernel, so it estimates
  W2(mu * N_h, nu * N_h). ``h`` is given as a fraction of the cloud scale.
* Sinkhorn is reported as the *debiased* divergence
      S_eps(a,b) = OT_eps(a,b) - OT_eps(a,a)/2 - OT_eps(b,b)/2,
  which is the standard fix for the entropic bias and is non-negative.
* All four use the squared Euclidean ground cost.

Usage:
    python scripts/ruler_floor_compare.py --subsample 2000 --draws 3
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "results" / "fullscale" / "data" / "full"
OUT = ROOT / "results" / "fullscale" / "ruler_compare"
CHECKPOINT = (ROOT / "results" / "fullscale" / "optimal_budget_ablation"
              / "two_32000" / "mf_two_param.pt")

CELLS = [("s00_m00", 10.0, 0.1), ("s00_m09", 10.0, 10.0)]
SMOOTH = (0.1, 0.3, 1.0)
EPSILONS = (0.02, 0.1)
SLICES = 512


def sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import cdist

    return cdist(np.ascontiguousarray(a, dtype=np.float64),
                 np.ascontiguousarray(b, dtype=np.float64), metric="sqeuclidean")


def exact_w2_sq(a: np.ndarray, b: np.ndarray) -> float:
    import ot

    cost = sqdist(a, b)
    n = len(a)
    w = np.full(n, 1.0 / n)
    value, info = ot.emd2(w, w, cost, log=True, numItermax=5_000_000)
    if int(info.get("result_code", -1)) != 1:
        raise RuntimeError(f"OT failed: {info.get('warning')}")
    return float(max(value, 0.0))


def sinkhorn_divergence_sq(a: np.ndarray, b: np.ndarray, eps: float) -> float:
    """Debiased (Sinkhorn) divergence, squared cost, returned in squared units."""
    import ot

    n = len(a)
    w = np.full(n, 1.0 / n)
    ab = ot.sinkhorn2(w, w, sqdist(a, b), eps, numItermax=2000, stopThr=1e-9)
    aa = ot.sinkhorn2(w, w, sqdist(a, a), eps, numItermax=2000, stopThr=1e-9)
    bb = ot.sinkhorn2(w, w, sqdist(b, b), eps, numItermax=2000, stopThr=1e-9)
    return float(max(ab - 0.5 * aa - 0.5 * bb, 0.0))


def sliced_w2_sq(a: np.ndarray, b: np.ndarray, directions: np.ndarray) -> float:
    """Sliced W2, squared units.

    For each unit direction w, the 1-D distance is exact (sort and difference), and
    E_w (Delta . w)^2 = |Delta|^2 / 3 in d = 3, so the average over directions must
    be taken with ``mean`` over slices and summed over nothing. Getting this wrong
    scales the answer by the number of slices.
    """
    pa = np.sort(a @ directions.T, axis=0)
    pb = np.sort(b @ directions.T, axis=0)
    return float(np.mean(np.mean((pa - pb) ** 2, axis=0)))


def predict(source: np.ndarray, sigma: float, mu: float) -> np.ndarray:
    import torch
    sys.path.insert(0, str(ROOT / "upstream" / "MF-DeepParticle" / "deepparticle"))
    from fullscale.model import sample_two_param
    from fullscale.train import load_two

    model, _ = load_two(CHECKPOINT, "cpu")
    with torch.no_grad():
        out = sample_two_param(model, torch.from_numpy(source.astype(np.float32)), sigma, mu)
    return out.numpy().astype(np.float64)


def timed(fn, *args) -> tuple[float, float]:
    started = time.perf_counter()
    value = fn(*args)
    return value, time.perf_counter() - started


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsample", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--seed", type=int, default=24680)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda t: print(f"[{time.strftime('%H:%M:%S')}] {t}", flush=True)
    rng = np.random.default_rng(a.seed)
    m = a.subsample
    directions = rng.standard_normal((SLICES, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    rows = []
    for key, sigma, mu in CELLS:
        path = DATA / "clouds" / f"{key}.npz"
        if not path.is_file():
            log(f"{key}: missing, skipped")
            continue
        with np.load(path, allow_pickle=False) as payload:
            reference = payload["reference"].astype(np.float64)
            source = payload["source"].astype(np.float64)
        model_cloud = predict(source, sigma, mu)
        scale = float(np.sqrt(reference.var(0).mean()))
        log(f"=== {key} sigma={sigma:g} mu={mu:g}  cloud scale {scale:.2f} ===")

        def score(points_p, points_q, ruler):
            if ruler == "exact":
                return exact_w2_sq(points_p, points_q)
            if ruler.startswith("smooth"):
                h = float(ruler.split("=")[1]) * scale
                noise = rng.standard_normal((2 * m, 3))
                left = points_p + h * noise[:m]
                right = points_q + h * noise[m:]
                return exact_w2_sq(left, right)
            if ruler.startswith("sinkhorn"):
                eps = float(ruler.split("=")[1]) * scale ** 2
                return sinkhorn_divergence_sq(points_p, points_q, eps)
            if ruler == "sliced":
                return sliced_w2_sq(points_p, points_q, directions)
            raise ValueError(ruler)

        rulers = (["exact"] + [f"smooth={h}" for h in SMOOTH]
                  + [f"sinkhorn={e}" for e in EPSILONS] + ["sliced"])

        for ruler in rulers:
            plugs, floors, dt = [], [], []
            for _ in range(a.draws):
                idx = rng.choice(len(reference), size=3 * m, replace=False)
                ref_a, ref_b, mod = idx[:m], idx[m:2 * m], idx[2 * m:]
                value, elapsed = timed(score, model_cloud[mod], reference[ref_a], ruler)
                plugs.append(value)
                dt.append(elapsed)
                value, elapsed = timed(score, reference[ref_b], reference[ref_a], ruler)
                floors.append(value)
                dt.append(elapsed)
            row = {
                "key": key, "sigma": sigma, "mu": mu, "subsample": m,
                "ruler": ruler, "draws": a.draws,
                "plug_in": math.sqrt(float(np.mean(plugs))),
                "floor": math.sqrt(float(np.mean(floors))),
                "plug_in_sd": float(np.std(np.sqrt(plugs), ddof=1)) if a.draws > 1 else 0.0,
                "floor_sd": float(np.std(np.sqrt(floors), ddof=1)) if a.draws > 1 else 0.0,
                "seconds_per_solve": float(np.mean(dt)),
            }
            row["floor_share"] = (row["floor"] / row["plug_in"]) ** 2
            row["excess"] = math.sqrt(max(row["plug_in"] ** 2 - row["floor"] ** 2, 0.0))
            rows.append(row)
            log(f"  {ruler:<14} plug-in {row['plug_in']:.5f}  floor {row['floor']:.5f}  "
                f"share {100 * row['floor_share']:5.1f}%  excess {row['excess']:.5f}  "
                f"{row['seconds_per_solve']:.2f}s")

        del model_cloud

    print(f"\nm = {m}, {a.draws} disjoint 3-block splits per cell")
    print(f"{'cell':<9}{'ruler':<15}{'plug-in':>10}{'floor':>10}{'floor%':>8}"
          f"{'excess':>10}{'sec':>8}")
    for r in rows:
        print(f"{r['key']:<9}{r['ruler']:<15}{r['plug_in']:>10.5f}{r['floor']:>10.5f}"
              f"{100 * r['floor_share']:>7.1f}%{r['excess']:>10.5f}"
              f"{r['seconds_per_solve']:>8.2f}")

    print("\nreading the table")
    print("  floor%  share of the reported squared distance that is measurement floor")
    print("  excess  sqrt(plug-in^2 - floor^2): the same comparison with the floor")
    print("          removed in quadrature -- the optimistic decomposition this")
    print("          repository already uses, applied here to every ruler")
    print("  sec     wall-clock per solve at this m, single CPU core")

    if rows:
        with (OUT / f"ruler_m{m}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (OUT / f"ruler_m{m}.json").write_text(
            json.dumps({"subsample": m, "draws": a.draws, "slices": SLICES,
                        "smooth_fractions": list(SMOOTH), "epsilons": list(EPSILONS),
                        "rows": rows}, indent=2), encoding="utf-8")
        print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
