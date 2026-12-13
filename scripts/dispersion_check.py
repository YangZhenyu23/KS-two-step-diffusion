"""Is the model cloud under-dispersed relative to a real sample?

A generative model that predicts the conditional mean of a stochastic map is
*less* spread out than a single realisation. That matters for the floor: an
under-dispersed prediction can sit closer to the reference than an independent
sample does, so a ratio below one is not automatic evidence of quality. This
script measures the dispersion directly -- no OT, no GPU.

Reported per cell
-----------------
    axis std ratio      std(model) / std(reference), per coordinate
    trace ratio         tr Cov(model) / tr Cov(reference)
    volume ratio        det Cov(model) / det Cov(reference), cube-rooted
    marginal W2         1-D exact W2 per coordinate, model vs reference

The 1-D marginals are exact (sort and difference), so they carry no floor of
their own beyond ordinary sampling noise, which is measured here by comparing
two disjoint halves of the reference cloud.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "results" / "fullscale" / "data" / "full"
OUT = ROOT / "results" / "fullscale" / "dispersion"
CHECKPOINT = (ROOT / "results" / "fullscale" / "optimal_budget_ablation"
              / "two_32000" / "mf_two_param.pt")

CELLS = [("s00_m00", 10.0, 0.1), ("s00_m09", 10.0, 10.0)]


def predict(source: np.ndarray, sigma: float, mu: float) -> np.ndarray:
    import torch
    sys.path.insert(0, str(ROOT / "upstream" / "MF-DeepParticle" / "deepparticle"))
    from fullscale.model import sample_two_param
    from fullscale.train import load_two

    model, _ = load_two(CHECKPOINT, "cpu")
    with torch.no_grad():
        out = sample_two_param(model, torch.from_numpy(source.astype(np.float32)), sigma, mu)
    return out.numpy().astype(np.float64)


def w2_1d_sq(a: np.ndarray, b: np.ndarray) -> float:
    order_a, order_b = np.sort(a), np.sort(b)
    return float(np.mean((order_a - order_b) ** 2))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda t: print(f"[{time.strftime('%H:%M:%S')}] {t}", flush=True)
    rng = np.random.default_rng(4242)
    m = 20_000

    rows = []
    for key, sigma, mu in CELLS:
        path = DATA / "clouds" / f"{key}.npz"
        if not path.is_file():
            log(f"{key}: missing, skipped")
            continue
        with np.load(path, allow_pickle=False) as payload:
            reference = payload["reference"].astype(np.float64)
            source = payload["source"].astype(np.float64)
        model = predict(source, sigma, mu)
        log(f"=== {key} sigma={sigma:g} mu={mu:g} ===")

        idx = rng.choice(len(reference), size=3 * m, replace=False)
        a, b, c = idx[:m], idx[m:2 * m], idx[2 * m:]

        ref_a, ref_b, mod = reference[a], reference[b], model[c]
        std_ref, std_ref2, std_mod = ref_a.std(0), ref_b.std(0), mod.std(0)
        cov_ref = np.cov(ref_a, rowvar=False)
        cov_mod = np.cov(mod, rowvar=False)

        row = {
            "key": key, "sigma": sigma, "mu": mu, "n": m,
            "std_reference": std_ref.tolist(),
            "std_reference_split_half": std_ref2.tolist(),
            "std_model": std_mod.tolist(),
            "axis_std_ratio": (std_mod / std_ref).tolist(),
            "axis_std_ratio_split_half": (std_ref2 / std_ref).tolist(),
            "trace_ratio": float(np.trace(cov_mod) / np.trace(cov_ref)),
            "trace_ratio_split_half": float(np.trace(np.cov(ref_b, rowvar=False))
                                            / np.trace(cov_ref)),
            "det_ratio_cuberoot": float((np.linalg.det(cov_mod)
                                         / np.linalg.det(cov_ref)) ** (1.0 / 3.0)),
            "marginal_w2_model": [math.sqrt(w2_1d_sq(mod[:, k], ref_a[:, k]))
                                  for k in range(3)],
            "marginal_w2_split_half": [math.sqrt(w2_1d_sq(ref_b[:, k], ref_a[:, k]))
                                       for k in range(3)],
            "mean_shift": (mod.mean(0) - ref_a.mean(0)).tolist(),
            "mean_shift_split_half": (ref_b.mean(0) - ref_a.mean(0)).tolist(),
        }
        rows.append(row)
        log(f"  axis std ratio      {np.round(row['axis_std_ratio'], 4)}  "
            f"(split-half null {np.round(row['axis_std_ratio_split_half'], 4)})")
        log(f"  trace ratio         {row['trace_ratio']:.4f}  "
            f"(null {row['trace_ratio_split_half']:.4f})")
        log(f"  marginal W2 model   {np.round(row['marginal_w2_model'], 5)}")
        log(f"  marginal W2 null    {np.round(row['marginal_w2_split_half'], 5)}")

    # the marginal W2 null is the 1-D floor; a model below it on an axis is
    # under-dispersed on that axis
    print(f"\nn = {m} per cloud")
    for r in rows:
        below = [k for k in range(3)
                 if r["marginal_w2_model"][k] < r["marginal_w2_split_half"][k]]
        print(f"{r['key']:<9} trace ratio {r['trace_ratio']:.3f} "
              f"(null {r['trace_ratio_split_half']:.3f})  "
              f"axes below the 1-D floor: {below if below else 'none'}")

    (OUT / "dispersion.json").write_text(json.dumps({"n": m, "rows": rows}, indent=2),
                                        encoding="utf-8")
    print(f"\nwrote {OUT / 'dispersion.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
