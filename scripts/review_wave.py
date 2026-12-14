"""Validate cloud wave 1 from its exported metrics, without loading particle clouds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fullscale import grid as G
from scripts import cloud_conditioning as queue
from scripts import decompose_transport as transport


def oracle(rows):
    """Fixed occupied-bin measures, no rebinning. Not an inference method."""
    result = {}
    for model, region in sorted({(r["model"], r["region"]) for r in rows}):
        group = [r for r in rows if r["model"] == model and r["region"] == region]
        r, s, h, w = np.array([[row[k] for k in ("ref_rms", "pred_rms", "shape_sq", "w2")]
                                for row in group]).T
        # After matching centers, cost at predicted radius a is
        # r^2 + a^2 - 2*r*a*(1 - W2(unit_ref,unit_pred)^2/2).
        dist2 = h / (r * s)
        optimal = r * np.maximum(0, 1 - dist2 / 2)
        best = np.sqrt(np.maximum(0, r**2 - optimal**2))
        result.setdefault(model, {})[region] = {
            "under": int(sum(s < r)), "unit_shape_w2": float(np.sqrt(dist2).mean()),
            "oracle_w2": float(best.mean()), "max_gain": float(1 - best.mean() / w.mean())}
    return result


def review(report, summary, detail):
    if report["seeds"] != list(queue.SEEDS) or report["n_held_out"] != 160:
        raise ValueError("wrong conditioning cohort")
    scores = report["scores"]
    comparisons = {}
    for name in (*queue.BASE, *queue.NEW):
        values = np.asarray(scores[name])
        if values.shape != (3,) or not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError(f"invalid seed means: {name}")
        comparisons[name] = queue.compare(values, scores["lhs"])
    comparisons["physical_vs_zscore"] = queue.compare(scores["physical_zscore"],
                                                       scores["zscore_grid_v2"])
    trained = queue.read(transport.BASE / "summary_s88.json")["train_cells"]
    if sorted(trained) != sorted(summary["train_cells"]) or summary["bins"] != G.BINS:
        raise ValueError("wrong extrapolation cohort")
    regions = transport.regions(trained)
    expected = {(key, model) for key in regions for model in ("mf", "mf_dp")}
    fields = ("ref_rms", "pred_rms", "variance_ratio", "w2", "w2_squared",
              "reconstruction_error", *transport.PARTS)
    rows = []
    with detail.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key, model = row["key"], row["model"]
            if (key, model) not in expected or regions[key] != row["region"]:
                raise ValueError(f"unexpected duplicate or region for {key}/{model}")
            expected.remove((key, model))
            row.update({k: float(row[k]) for k in fields})
            if (not all(np.isfinite(row[k]) and row[k] >= 0 for k in fields)
                    or min(row["ref_rms"], row["pred_rms"]) <= 0):
                raise ValueError("non-finite or negative score")
            total = row["w2_squared"]
            if max(abs(total - sum(row[k] for k in transport.PARTS)),
                   abs(total - row["w2"] ** 2), row["reconstruction_error"]) > 1e-8:
                raise ValueError(f"failed reconstruction: {key}")
            rows.append(row)
    if expected:
        raise ValueError(f"missing {len(expected)} P4 rows")
    models = transport.aggregate(rows)
    for name, groups in models.items():
        for region, group in groups.items():
            stored = summary["models"][name][region]
            if (stored["n"] != group["n"] or
                    any(abs(stored["mean"][k]-v) > 1e-10 for k, v in group["mean"].items())):
                raise ValueError(f"summary mismatch: {name}/{region}")
    return {"comparisons": comparisons, "models": models, "oracle": oracle(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder containing the three metric exports")
    parser.add_argument("--archive", action="store_true", help="write verified metrics, no particles")
    args = parser.parse_args()
    root = args.directory
    paths = [root / name for name in ("physical_zscore_report.json", "summary.json", "detail.csv")]
    for path in paths:
        print(path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
    result = review(queue.read(paths[0]), queue.read(paths[1]), paths[2])
    if args.archive:
        out = G.RESULTS / "wave1_review"
        frozen = queue.read(out / "conditioning.json")
        if (queue.read(paths[0])["scores"] != frozen["scores"]
                or hashlib.sha256(paths[0].read_bytes()).hexdigest() != frozen["source_sha256"]):
            raise ValueError("not the frozen wave 1 conditioning report")
        if any(p.stat().st_size >= 5_000_000 for p in paths):
            raise ValueError("unexpectedly large export")
        result["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        (out / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    for name, values in result["comparisons"].items():
        print(name, *(f"{values[k]:.6f}" for k in ("candidate", "delta", "threshold")))
    for model, groups in result["models"].items():
        for region, group in groups.items():
            print(model, region, group["n"], *(f"{group['mean'][k]:.7f}" for k in
                  ("w2", "variance_ratio", *transport.PARTS)), group["share"])
        print(model, result["oracle"][model])


if __name__ == "__main__":
    main()
