"""Evaluate frozen two-parameter models on one shared 16^3 grid per cell.

python scripts/decompose_transport.py --out results/fullscale/transport_s88
python scripts/decompose_transport.py --mf path/to/mf_two_param.pt --out results/fullscale/other

The shape term is r_ref*r_pred times the exact squared W2 between centered,
unit-RMS measures. Transform the occupied bin centers, never re-bin them.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fullscale import evaluate as E, grid as G

BASE = G.RESULTS / "extrapolation"
PARTS = ("center_sq", "scale_sq", "shape_sq")


def moments(measure):
    x, w = measure
    mean = w @ x
    centered = x - mean
    rms = math.sqrt(float(w @ np.sum(centered**2, axis=1)))
    return mean, rms, (centered / rms, w) if rms else None


def decompose(reference, prediction):
    score = E.solve(reference, prediction)
    total = score["w2_squared"]
    m, r, unit_ref = moments(reference)
    n, s, unit_pred = moments(prediction)
    center = float((m - n) @ (m - n))
    scale = (r - s)**2
    shape = r * s * E.solve(unit_ref, unit_pred)["w2_squared"] if r and s else 0.0
    error = abs(total - (center + scale + shape))
    if (not all(math.isfinite(x) and x >= 0 for x in (total, center, scale, shape))
            or error > E.GAP_TOL * max(1.0, total)):
        raise ArithmeticError(f"invalid W2² decomposition: {total=} {center=} {scale=} {shape=}")
    return {"w2": score["w2"], "w2_squared": total, "center_sq": center,
            "scale_sq": scale, "shape_sq": shape, "ref_rms": r, "pred_rms": s,
            "variance_ratio": (s / r)**2 if r else None, "reconstruction_error": error}


def score_cell(reference, predictions):
    edges = E.shared_edges([reference, *predictions.values()], G.BINS)
    ref = E.measure(reference, edges, G.BINS)
    return [{"model": name, **decompose(ref, E.measure(cloud, edges, G.BINS))}
            for name, cloud in predictions.items()]


def regions(train_keys):
    cells = G.full_grid()
    train = [c for c in cells if c.key in train_keys]
    if not train or len(train) != len(train_keys):
        raise ValueError("expected nonempty, unique training keys from the full grid")
    i, j = zip(*[(c.i, c.j) for c in train])
    labels = {}
    for cell in cells:
        shear = not min(i) <= cell.i <= max(i)
        diffusion = not min(j) <= cell.j <= max(j)
        labels[cell.key] = ("train" if cell.key in train_keys else
                            "corner" if shear and diffusion else
                            "sigma_extrap" if shear else "mu_extrap" if diffusion else
                            "interpolation")
    return labels


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["region"]].append(row)
        groups[row["model"], "all"].append(row)
    result = {}
    for (model, region), group in groups.items():
        means = {k: sum(row[k] for row in group) / len(group)
                 for k in ("w2", "w2_squared", *PARTS, "ref_rms", "pred_rms")}
        ratios = [row["variance_ratio"] for row in group if row["variance_ratio"] is not None]
        means["variance_ratio"] = sum(ratios) / len(ratios) if ratios else None
        total = means["w2_squared"]
        result.setdefault(model, {})[region] = {
            "n": len(group), "mean": means, "n_variance_ratio": len(ratios),
            "share": {k: means[k] / total if total else None for k in PARTS},
            "max_reconstruction_error": max(row["reconstruction_error"] for row in group),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mf", type=Path, help="custom MF checkpoint (defaults to MF only)")
    dp = parser.add_mutually_exclusive_group()
    dp.add_argument("--dp", type=Path, help="DP checkpoint for the selected MF")
    dp.add_argument("--mf-only", action="store_true", help="skip the default s88 corrector")
    parser.add_argument("--out", type=Path, default=G.RESULTS / "transport_s88")
    args = parser.parse_args()

    import torch
    from fullscale.model import sample_two_param
    from fullscale.train import load_cell, load_two
    from scripts.dp_refine import apply_corrector, load_corrector

    mf_path = args.mf or BASE / "mf_s88/mf_two_param.pt"
    dp_path = args.dp
    if not args.mf and not args.mf_only and not dp_path:
        dp_path = BASE / "dp_s88/dp_corrector.pt"
    mf, meta = load_two(mf_path)
    device = str(next(mf.parameters()).device)
    corrector = load_corrector(dp_path, device) if dp_path else None
    train = meta["cells"]
    if not args.mf:
        summary = json.loads((BASE / "summary_s88.json").read_text(encoding="utf-8"))
        if sorted(train) != sorted(summary["train_cells"]):
            raise ValueError("MF checkpoint and summary_s88.json disagree on training cells")
    labels = regions(train)
    rows = []
    with torch.inference_mode():
        for k, cell in enumerate(G.full_grid(), 1):
            clouds = load_cell(cell)["clouds"]
            x = sample_two_param(mf, torch.from_numpy(clouds["source"]), cell.sigma, cell.mu)
            preds = {"mf": x.numpy()}
            if corrector is not None:
                preds["mf_dp"] = apply_corrector(corrector, x, cell.sigma, cell.mu).numpy()
            for row in score_cell(clouds["reference"], preds):
                rows.append({**cell.meta(), "region": labels[cell.key], **row})
            if k % 10 == 0:
                print(f"{k}/{len(labels)} cells", flush=True)

    E.write_csv(args.out / "detail.csv", rows)
    E.write_json(args.out / "summary.json", {
        "mf": str(mf_path), "dp": str(dp_path) if dp_path else None, "device": device,
        "bins": G.BINS, "grid": "per-cell shared across reference and all predictions",
        "train_cells": train, "models": aggregate(rows),
    })
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
