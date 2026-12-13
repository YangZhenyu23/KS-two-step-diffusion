"""Does the centred (debiased) estimator of Papp & Sherlock work on our clouds?

The problem
-----------
W2 between two finite samples is biased upward: two independent samples of the
*same* law already sit at positive distance. Call that the floor F(m). A perfect
predictor therefore scores F(m), not zero, and any model's measured distance is a
mixture of its own error and F(m).

The fix in the literature
-------------------------
Papp & Sherlock (arXiv:2203.11627) centre the plug-in estimator against a
self-distance term computed from an independent reference draw:

    U = W2^2(ref2, model) - W2^2(ref2, ref1)     approximate upper bound
    L = [ W2(ref2, model) - W2(ref2, ref1) ]^2   approximate lower bound

Both are in *squared* units, and both have expectation decreasing to zero with the
true squared distance, so they stay informative at any sample size. This script
reports them in those units, and -- crucially -- alongside the same statistics
computed for a *known-perfect* predictor, so the reader can see the estimator's
own residual bias instead of having to trust a theoretical claim.

The perfect-predictor control
-----------------------------
Take a fresh subsample of the reference cloud as the "model". Its distribution is
exactly right by construction, so whatever U and L come out are pure artefact. Any
model whose U is inside the spread of that control is not distinguishable from
perfect at this sample size. This is the operational version of the paper's
"centred estimators are informative" statement.

Usage:
    python scripts/centered_estimator_check.py --subsample 2000 --draws 5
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
OUT = ROOT / "results" / "fullscale" / "centered_estimator"
CHECKPOINT = (ROOT / "results" / "fullscale" / "optimal_budget_ablation"
              / "two_32000" / "mf_two_param.pt")

CELLS = [("s00_m00", 10.0, 0.1), ("s00_m09", 10.0, 10.0)]


def exact_w2_sq(a: np.ndarray, b: np.ndarray) -> float:
    import ot
    from scipy.spatial.distance import cdist

    cost = cdist(np.ascontiguousarray(a, dtype=np.float64),
                 np.ascontiguousarray(b, dtype=np.float64), metric="sqeuclidean")
    n = len(a)
    w = np.full(n, 1.0 / n)
    value, info = ot.emd2(w, w, cost, log=True, numItermax=5_000_000)
    if int(info.get("result_code", -1)) != 1:
        raise RuntimeError(f"OT failed: {info.get('warning')}")
    return float(max(value, 0.0))


def centred(plug_sq: float, floor_sq: float) -> dict:
    """Papp & Sherlock's U and L, kept in squared units."""
    u = plug_sq - floor_sq
    d_plug, d_floor = math.sqrt(max(plug_sq, 0.0)), math.sqrt(max(floor_sq, 0.0))
    signed = d_plug - d_floor
    lower = math.copysign(signed * signed, signed) if signed else 0.0
    return {
        "U_sq": u,                              # canonical, squared units
        "L_sq": lower,                          # canonical, squared units
        "U_distance": math.sqrt(u) if u > 0 else None,
        "L_signed_distance": signed,
    }


def predict(source: np.ndarray, sigma: float, mu: float) -> np.ndarray:
    import torch
    sys.path.insert(0, str(ROOT / "upstream" / "MF-DeepParticle" / "deepparticle"))
    from fullscale.model import sample_two_param
    from fullscale.train import load_two

    model, _ = load_two(CHECKPOINT, "cpu")
    with torch.no_grad():
        out = sample_two_param(model, torch.from_numpy(source.astype(np.float32)), sigma, mu)
    return out.numpy().astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsample", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--seed", type=int, default=11235)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda t: print(f"[{time.strftime('%H:%M:%S')}] {t}", flush=True)
    rng = np.random.default_rng(a.seed)
    m = a.subsample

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
        log(f"=== {key} sigma={sigma:g} mu={mu:g} ===")

        model_draws, null_draws, plugs, floors = [], [], [], []
        for d in range(a.draws):
            # five disjoint blocks; nothing is ever reused across a comparison
            idx = rng.choice(len(reference), size=5 * m, replace=False)
            ref1, ref2 = reference[idx[:m]], reference[idx[m:2 * m]]
            per1, per2 = reference[idx[2 * m:3 * m]], reference[idx[3 * m:4 * m]]
            mod = model_cloud[idx[4 * m:]]

            floor = exact_w2_sq(ref2, ref1)
            plug = exact_w2_sq(mod, ref1)
            perfect = exact_w2_sq(per1, ref1)
            perfect_floor = exact_w2_sq(per2, per1)

            real = centred(plug, floor)
            null = centred(perfect, perfect_floor)
            model_draws.append(real)
            null_draws.append(null)
            plugs.append(math.sqrt(plug))
            floors.append(math.sqrt(floor))
            log(f"  draw {d}: W2(model,ref) {math.sqrt(plug):.5f}  "
                f"W2(ref,ref') {math.sqrt(floor):.5f}  "
                f"U {real['U_sq']:+.6f}  L {real['L_sq']:+.6f}  "
                f"| null U {null['U_sq']:+.6f}")

        def summary(draws, field):
            values = np.array([d[field] for d in draws], dtype=float)
            return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0

        row = {"key": key, "sigma": sigma, "mu": mu, "subsample": m, "draws": a.draws}
        for field in ("U_sq", "L_sq"):
            mean, sd = summary(model_draws, field)
            row[f"model_{field}_mean"], row[f"model_{field}_sd"] = mean, sd
            mean, sd = summary(null_draws, field)
            row[f"null_{field}_mean"], row[f"null_{field}_sd"] = mean, sd
        row["plug_in_w2_mean"] = float(np.mean(plugs))
        row["floor_w2_mean"] = float(np.mean(floors))
        row["floor_share"] = (row["floor_w2_mean"] / row["plug_in_w2_mean"]) ** 2
        rows.append(row)
        log(f"  -> model U {row['model_U_sq_mean']:+.6f} +- {row['model_U_sq_sd']:.6f}   "
            f"perfect-model U {row['null_U_sq_mean']:+.6f} +- {row['null_U_sq_sd']:.6f}")

        del model_cloud

    if not rows:
        print("nothing measured")
        return 0

    print(f"\nm = {m}, {a.draws} draws per cell. U and L are in SQUARED distance")
    print("units, as in Papp & Sherlock. The perfect-model row is the control.\n")
    print(f"{'cell':<9}{'model U':>12}{'sd':>10}{'perfect U':>12}{'sd':>10}"
          f"{'U / null sd':>13}")
    for r in rows:
        ratio = (r["model_U_sq_mean"] / r["null_U_sq_sd"]) if r["null_U_sq_sd"] else float("nan")
        print(f"{r['key']:<9}{r['model_U_sq_mean']:>+12.6f}{r['model_U_sq_sd']:>10.6f}"
              f"{r['null_U_sq_mean']:>+12.6f}{r['null_U_sq_sd']:>10.6f}{ratio:>13.1f}")

    print("\nreading the table")
    print("  model U       centred estimate of the model's squared error")
    print("  perfect U     the same statistic for a predictor that is exactly right;")
    print("                nonzero only because U itself is a random variable")
    print("  U / null sd   how many control standard deviations the model sits above")
    print("                the artefact level. Below ~2 means indistinguishable")

    with (OUT / f"centered_m{m}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / f"centered_m{m}.json").write_text(
        json.dumps({"subsample": m, "draws": a.draws, "rows": rows}, indent=2),
        encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
