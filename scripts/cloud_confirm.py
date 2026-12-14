"""Locked-model check on parameters that were not used to choose the method.

The selected predictor is the frozen direct MeanFlow plus the scalar
center/radius calibration fit on the 45 training cells. Covariance, shape
retraining and DP stay recorded negatives. This stage simulates only the 15
off-grid clouds named in the research plan, reuses five existing mu=10 clouds,
and does not train.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fullscale.grid import MU_GRID, SIGMA_GRID
from scripts import cloud_followup as follow
from scripts import cloud_shape as p5

SIGMAS = (30., 80., 130., 170., 200.)
NEW_MUS = (5., 6.3, 7.94)
REUSED_MU = 10.
TRAIN_MU_MAX = 3.981071705535
SEEDS = (88, 89, 90)
ARMS = ("direct", "direct_two", "calibrated", "calibrated_two")
OUT = follow.OUT.parent / "confirm_v1"


def probes():
    """Fifteen new clouds, plus five on-grid mu=10 clouds at the same shear values."""
    rows = []
    for sigma in SIGMAS:
        shear = SIGMA_GRID.index(float(sigma))
        for mu in (*NEW_MUS, REUSED_MU):
            reused = f"s{shear:02d}_m09" if mu == REUSED_MU else None
            if reused:
                region = "reused_inside" if sigma <= 150 else "reused_corner"
            else:
                region = "mu_continuation" if sigma <= 150 else "corner"
            rows.append({
                "key": f"c_s{sigma:g}_m{str(mu).replace('.', 'p')}",
                "sigma": float(sigma), "mu": float(mu),
                "region": region,
                "new": reused is None, "reuse_key": reused,
                "log10_mu_ratio": math.log10(mu / TRAIN_MU_MAX),
                "sigma_past_box": max(0., sigma - 150.),
            })
    if len(rows) != 20 or sum(row["new"] for row in rows) != 15:
        raise ValueError("confirmation design changed")
    if len({row["key"] for row in rows}) != 20 or MU_GRID.index(REUSED_MU) != 9:
        raise ValueError("duplicate confirmation keys or unexpected mu=10 index")
    if any(row["mu"] in MU_GRID for row in rows if row["new"]):
        raise ValueError("a new cloud landed on the old grid")
    return rows


def noise_seed(index):
    """Stay clear of generate.py's seeds, which use offsets 0..199."""
    if not 0 <= index < 15:
        raise ValueError("only the 15 new clouds receive a simulation seed")
    return 88 + 1009 * (1000 + index)


def gate(calibrated, direct):
    result = p5.queue.compare(list(calibrated), list(direct))
    result["gain"] = 1 - sum(calibrated) / sum(direct)
    result["wins"] = sum(a < b for a, b in zip(calibrated, direct))
    result["passed_confirm"] = bool(
        result["passed"] and result["gain"] >= .20 and result["wins"] == len(calibrated))
    return result


def _spec(cells, seed):
    model = p5.model_for(cells, True, seed)
    spec = model.moment_spec
    if spec["cells"] != [c.key for c in cells]:
        raise ValueError(f"moment fit does not match the frozen training cells, seed {seed}")
    return spec


def simulate_new(initial):
    from fullscale.generate import array_sha256, simulate
    from fullscale.grid import Config

    folder = OUT / "clouds"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "clouds.json"
    saved = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    fresh = [row for row in probes() if row["new"]]
    for index, row in enumerate(fresh):
        path = folder / f"{row['key']}.npz"
        record = saved.get(row["key"])
        if record and path.is_file():
            with np.load(path, allow_pickle=False) as payload:
                if array_sha256(payload["reference"]) == record["reference_sha256"]:
                    print(f"KS_CLOUD: {row['key']} cached", flush=True)
                    continue
        target = simulate(initial, type("Probe", (), row)(), Config(device="cuda"), noise_seed(index))
        meta = {"key": row["key"], "sigma": row["sigma"], "mu": row["mu"],
                "noise_seed": noise_seed(index), "particles": int(len(target))}
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, reference=target, meta=np.asarray(json.dumps(meta)))
        temporary.replace(path)
        saved[row["key"]] = {**meta, "reference_sha256": array_sha256(target)}
        manifest.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        print(f"KS_CLOUD: simulated {row['key']} sigma={row['sigma']:g} mu={row['mu']:g}", flush=True)
    if len(saved) != 15:
        raise ValueError("expected 15 new reference clouds")
    return saved


def reference_for(row, generated):
    from fullscale.grid import DATA

    if row["new"]:
        path = OUT / "clouds" / f"{row['key']}.npz"
        digest = generated[row["key"]]["reference_sha256"]
    else:
        path = DATA / "clouds" / f"{row['reuse_key']}.npz"
        digest = None
    with np.load(path, allow_pickle=False) as payload:
        reference = np.asarray(payload["reference"], dtype=np.float32)
    if digest is not None:
        from fullscale.generate import array_sha256
        if array_sha256(reference) != digest:
            raise ValueError(f"cloud changed after simulation: {row['key']}")
    if reference.shape != (100_000, 3):
        raise ValueError(f"unexpected cloud shape at {row['key']}")
    return reference


def score_seed(cells, seed, initial, generated, spec):
    import torch
    from fullscale.evaluate import write_csv
    from fullscale.model import sample_two_param
    from fullscale.scale_shape import normalize, restore
    from scripts.decompose_transport import aggregate, score_cell

    folder = OUT / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    summary = folder / "summary.json"
    if summary.is_file() and p5.queue.read(summary).get("complete"):
        return p5.queue.read(summary)
    direct = p5.model_for(cells, False, seed)
    source = torch.from_numpy(initial)
    rows = []
    points = probes()
    for row in points:
        one = sample_two_param(direct, source, row["sigma"], row["mu"])
        two = sample_two_param(direct, source, row["sigma"], row["mu"], steps=2)
        predictions = {}
        for origin, name in ((one, "direct"), (two, "direct_two")):
            predictions[name] = origin.numpy()
            unit, _, _ = normalize(origin[None])
            predictions[name.replace("direct", "calibrated")] = restore(
                unit[0], spec, row["sigma"], row["mu"]).numpy()
        reference = reference_for(row, generated)
        for scored in score_cell(reference, predictions):
            rows.append({**row, **scored})
        print(f"KS_SCORE: confirm seed={seed} {row['key']}", flush=True)
    stats = aggregate(rows)
    payload = {"complete": True, "seed": seed, "training": [c.key for c in cells],
               "moment_cells": spec["cells"], "models": stats}
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(summary)
    write_csv(folder / "detail.csv", rows)
    return payload


def region_mean(payload, arm, region):
    return payload["models"][arm][region]["mean"]["w2"]


def main():
    import fcntl
    lock = p5.queue.exp.OUT.parent / ".research-wave.lock"
    if not os.path.samestat(os.fstat(9), lock.stat()):
        raise RuntimeError("expected Bitahub exclusive queue lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finished = OUT / "decision.json"
    if finished.is_file():
        print("KS_SKIP: confirmation already recorded", p5.queue.read(finished), flush=True)
        return
    prior = p5.queue.read(follow.OUT / "moments_finished.json")
    if prior.get("reason") != "DP pilot failed; no extra DP fits":
        raise ValueError("confirmation starts only after the DP pilot stops")
    cells, _ = p5.manifest()
    for seed in SEEDS:
        for arm in ("direct", "shape"):
            folder = p5.OUT / arm / f"seed{seed}"
            for filename in ("mf_two_param.pt", "training_log.json"):
                if not (folder / filename).is_file():
                    raise FileNotFoundError(folder / filename)
    p5.queue.preflight()
    from fullscale.grid import DATA
    initial = np.load(DATA / "initial.npy")
    if initial.shape != (100_000, 3):
        raise ValueError("shared initial cloud is not the 100k training source")
    generated = simulate_new(initial)
    specs = [_spec(cells, seed) for seed in SEEDS]
    reference = np.asarray(specs[0]["coefficients"])
    for spec in specs[1:]:
        if not np.allclose(spec["coefficients"], reference, atol=2e-4, rtol=1e-3):
            raise ValueError("training-cell moment fit differs across seeds")
    reports = [score_seed(cells, seed, initial, generated, specs[0]) for seed in SEEDS]
    expected = {"mu_continuation": 9, "corner": 6, "reused_inside": 3, "reused_corner": 2}
    for report in reports:
        for region, count in expected.items():
            if report["models"]["direct"][region]["n"] != count:
                raise ValueError(f"{region} should contain {count} cells")
    by_region = {}
    for region in expected:
        by_region[region] = gate(
            [region_mean(report, "calibrated", region) for report in reports],
            [region_mean(report, "direct", region) for report in reports])
    calibrated, direct = [], []
    for report in reports:
        totals = []
        for region in ("mu_continuation", "corner"):
            group = report["models"]["calibrated"][region]
            other = report["models"]["direct"][region]
            totals.append((group["mean"]["w2"] * group["n"], other["mean"]["w2"] * other["n"], group["n"]))
        count = sum(item[2] for item in totals)
        calibrated.append(sum(item[0] for item in totals) / count)
        direct.append(sum(item[1] for item in totals) / count)
    by_region["new15"] = gate(calibrated, direct)
    if by_region["new15"]["n_seeds"] != 3:
        raise ValueError("confirmation requires three frozen seeds")
    result = {"primary_new_cells": 15, "comparisons": by_region,
              "passed": by_region["new15"]["passed_confirm"],
              "reused_mu10_reported_separately": True}
    temporary = finished.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(finished)
    print(f"KS_DECISION: confirm {json.dumps(result, allow_nan=False)}", flush=True)


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use the Bitahub queue with --confirm")
    main()
