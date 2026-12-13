"""Does pairing the reference draw cancel the floor?

The floor is common to any two models scored against the *same* reference sample:

    W2^2(ref, modelA) = floor(ref) + err^2(modelA)
    W2^2(ref, modelB) = floor(ref) + err^2(modelB)
    difference          = err^2(modelA) - err^2(modelB)

so a *paired* comparison of two models cancels the floor, while an unpaired one
does not: if model A is scored against reference draw 1 and model B against
reference draw 2, the two draws carry different floors and the difference is
contaminated by their difference.

This is the practical recommendation that follows from the resolution-floor
literature (split-half floors, paired designs, permutation tests): use the
absolute distance only to report a level, and use a paired statistic to decide
which model is better. Here the claim is measured rather than asserted.

Protocol per parameter cell
--------------------------
    paired     one index draw -> ref[idx] used for both models
    unpaired   two disjoint index draws -> ref[idx_a] for A, ref[idx_b] for B
    sd         spread of the per-draw difference across draws

If pairing works, ``sd(paired)`` is much smaller than ``sd(unpaired)`` and the
mean difference is essentially unchanged.

Usage:
    python scripts/paired_comparison_demo.py --subsample 2000 --draws 6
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
OUT = ROOT / "results" / "fullscale" / "paired_compare"
CKPT_TWO = (ROOT / "results" / "fullscale" / "optimal_budget_ablation"
            / "two_32000" / "mf_two_param.pt")
CKPT_ONE = (ROOT / "results" / "fullscale" / "optimal_budget_ablation"
            / "one_32000" / "mf_one_param.pt")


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


def sample_both(source: np.ndarray, sigma: float, mu: float):
    import torch
    sys.path.insert(0, str(ROOT / "upstream" / "MF-DeepParticle" / "deepparticle"))
    from fullscale.model import sample_one_param, sample_two_param
    from fullscale.train import load_one, load_two

    two, _ = load_two(CKPT_TWO, "cpu")
    one, _ = load_one(CKPT_ONE, "cpu")
    x = torch.from_numpy(source.astype(np.float32))
    with torch.no_grad():
        a = sample_two_param(two, x, sigma, mu).numpy().astype(np.float64)
        b = sample_one_param(one, x, sigma).numpy().astype(np.float64)
    return a, b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsample", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--seed", type=int, default=90210)
    ap.add_argument("--max-cells", type=int, default=2,
                    help="only the first few cells on disk; keeps the run short")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda t: print(f"[{time.strftime('%H:%M:%S')}] {t}", flush=True)
    rng = np.random.default_rng(a.seed)
    m = a.subsample

    cells = []
    for path in sorted((DATA / "clouds").glob("*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            meta = json.loads(payload["meta"].item())
        cells.append((path.stem, float(meta["sigma"]), float(meta["mu"])))
    if not cells:
        raise SystemExit("no clouds on disk")
    cells = cells[: a.max_cells]
    log(f"using {len(cells)} cells of the {len(cells)} requested")

    rows = []
    for key, sigma, mu in cells:
        with np.load(DATA / "clouds" / f"{key}.npz", allow_pickle=False) as payload:
            reference = payload["reference"].astype(np.float64)
            source = payload["source"].astype(np.float64)
        two, one = sample_both(source, sigma, mu)

        paired, unpaired, levels = [], [], []
        for _ in range(a.draws):
            idx = rng.choice(len(reference), size=3 * m, replace=False)
            idx_p, idx_a, idx_b = idx[:m], idx[m:2 * m], idx[2 * m:]

            ref_p = reference[idx_p]
            t_p = exact_w2_sq(two[idx_p], ref_p)
            o_p = exact_w2_sq(one[idx_p], ref_p)
            paired.append(t_p - o_p)
            levels.append((math.sqrt(t_p), math.sqrt(o_p), math.sqrt(exact_w2_sq(reference[idx_a],
                                                                               reference[idx_b]))))

            t_u = exact_w2_sq(two[idx_p], reference[idx_a])
            o_u = exact_w2_sq(one[idx_p], reference[idx_b])
            unpaired.append(t_u - o_u)

        paired = np.array(paired)
        unpaired = np.array(unpaired)
        level = np.array(levels)
        row = {
            "key": key, "sigma": sigma, "mu": mu, "subsample": m, "draws": a.draws,
            "paired_mean": float(paired.mean()),
            "paired_sd": float(paired.std(ddof=1)) if a.draws > 1 else 0.0,
            "unpaired_mean": float(unpaired.mean()),
            "unpaired_sd": float(unpaired.std(ddof=1)) if a.draws > 1 else 0.0,
            "w2_two_mean": float(level[:, 0].mean()),
            "w2_one_mean": float(level[:, 1].mean()),
            "floor_mean": float(level[:, 2].mean()),
        }
        row["variance_ratio"] = (row["unpaired_sd"] / row["paired_sd"]) ** 2 \
            if row["paired_sd"] > 0 else None
        row["paired_z"] = (row["paired_mean"] / row["paired_sd"] * math.sqrt(a.draws)
                           if row["paired_sd"] > 0 else None)
        row["unpaired_z"] = (row["unpaired_mean"] / row["unpaired_sd"] * math.sqrt(a.draws)
                             if row["unpaired_sd"] > 0 else None)
        rows.append(row)
        log(f"  {key} two {row['w2_two_mean']:.4f} one {row['w2_one_mean']:.4f} "
            f"floor {row['floor_mean']:.4f} | paired {row['paired_mean']:+.4f} "
            f"+- {row['paired_sd']:.4f}  unpaired {row['unpaired_mean']:+.4f} "
            f"+- {row['unpaired_sd']:.4f}  var ratio {row['variance_ratio']:.1f}x")

    print(f"\nm = {m}, {a.draws} draws per cell (squared units)")
    print(f"{'cell':<9}{'W2 two':>9}{'W2 one':>9}{'floor':>9}"
          f"{'paired d':>10}{'sd':>9}{'unpaired d':>12}{'sd':>9}{'var gain':>10}")
    for r in rows:
        print(f"{r['key']:<9}{r['w2_two_mean']:>9.4f}{r['w2_one_mean']:>9.4f}"
              f"{r['floor_mean']:>9.4f}{r['paired_mean']:>+10.4f}{r['paired_sd']:>9.4f}"
              f"{r['unpaired_mean']:>+12.4f}{r['unpaired_sd']:>9.4f}"
              f"{r['variance_ratio']:>9.1f}x")

    ratios = [r["variance_ratio"] for r in rows if r["variance_ratio"]]
    if ratios:
        print(f"\nmedian variance reduction from pairing: {np.median(ratios):.1f}x")
        print("  the same number of simulations therefore resolves a much smaller")
        print("  difference between the two models")

    if rows:
        with (OUT / f"paired_m{m}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (OUT / f"paired_m{m}.json").write_text(
            json.dumps({"subsample": m, "draws": a.draws, "rows": rows}, indent=2),
            encoding="utf-8")
        print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
