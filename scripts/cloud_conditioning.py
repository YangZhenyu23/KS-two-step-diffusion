"""Bounded first wave on the rented CUDA host. Default: print the plan only."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import sensitivity_experiment as exp
from fullscale import grid as G
from fullscale.sensitivity import MF_UPDATES_PER_CELL, N_TRAIN, SEEDS, two_se_decision

RUNS = exp.OUT / "runs"
HELD = exp.OUT / "lhs_only_heldout.json"
SCORE = "heldout_mf_lhs_only_heldout.json"
STEPS = MF_UPDATES_PER_CELL * N_TRAIN
BASE = {"lhs": "log10", "log10_norm": "log10_norm", "unit01": "unit01"}
# New run names must not collide with the registered comparison.
NEW = {"zscore_grid_v2": "zscore_grid_v2", "lhs_single_graph": "log10",
       "physical_zscore": "physical_zscore"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split():
    cells = exp._arm_points(exp._load_designs(), "lhs")
    if len(cells) != N_TRAIN or len(set(cells)) != N_TRAIN or not set(cells) <= set(G.full_grid()):
        raise ValueError("invalid LHS design")
    return cells, {c.key for c in G.full_grid() if c not in cells}


def check_score(score, arm, seed, held):
    rows = score["rows"]
    values = np.array([row["w2"] for row in rows], dtype=float)
    if (score["design"] != arm or score["seed"] != seed or score["kind"] != "mf"
            or len(rows) != score["n_held_out"] or len(rows) != len(held)
            or {row["key"] for row in rows} != held
            or not np.isfinite(values).all() or np.any(values < 0)
            or not math.isclose(float(values.mean()), score["mean_w2"], abs_tol=1e-10)):
        raise ValueError(f"unmatched score: {arm}/{seed}")
    return float(values.mean())


def check_run(folder, arm, seed, cells):
    from fullscale.train import load_two

    model, meta = load_two(folder / "mf_two_param.pt", "cpu")
    log = read(folder / "training_log.json")
    sampling = "single" if arm == "lhs_single_graph" else "mixed"
    if (model.conditioning != {**BASE, **NEW}[arm] or model.width != 64
            or model.hidden_layers != 3 or meta["seed"] != seed or meta["step"] != STEPS
            or meta["cells"] != [c.key for c in cells] or meta["n_train"] != G.N_PARTICLES
            or meta["bins"] != G.BINS or meta["sigma_grid"] != G.SIGMA_GRID
            or meta["mu_grid"] != G.MU_GRID or not log["cuda_graph"]
            or log["seed"] != seed or log["steps"] != STEPS or log["cells"] != meta["cells"]
            or log["batch_size"] != 4096 or log["lr"] != 1e-3
            or log.get("cell_sampling", "mixed" if arm in BASE else None) != sampling):
        raise ValueError(f"incompatible training protocol: {folder}")


def compare(values, baseline):
    result = two_se_decision(values, baseline)
    result["candidate"] = result.pop("mean_sensitivity")
    result["baseline"] = result.pop("mean_lhs")
    diff = np.subtract(baseline, values)
    result["paired_deltas"] = diff.tolist()
    result["paired_2se"] = float(2 * np.std(diff, ddof=1) / np.sqrt(len(diff)))
    return result


def preflight():
    if sys.platform != "linux":
        raise RuntimeError("cloud CUDA required; CPU training disabled")
    # Check for other jobs before importing libraries that can initialise CUDA.
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                    "--format=csv"], check=True)
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True)
    if any(pid.strip().isdigit() for pid in busy.splitlines()):
        raise RuntimeError("existing GPU process; leave it alone and retry later")
    import torch
    import ot  # Fail before spending GPU time if exact scoring is unavailable.

    if not torch.cuda.is_available():
        raise RuntimeError("cloud CUDA required; CPU training disabled")
    if "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("expected the rented RTX 4090")
    if not (exp.OUT / "normalization_verdict.json").is_file():
        raise RuntimeError("previous normalize stage unfinished; do not start a duplicate")
    for cell in G.full_grid():
        path = G.DATA / "clouds" / f"{cell.key}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)


def run(cells, held, workers, arms):
    from fullscale.train import train_two_param

    recorded = [G.Cell(p["i"], p["j"]).key for p in read(HELD)]
    if len(recorded) != len(held) or set(recorded) != held:
        raise ValueError("expected the exact LHS complement, not the 75-cell comparison")
    old = read(exp.OUT / "normalization_verdict.json")
    if old["held_out"] != len(held):
        raise ValueError("previous normalization report used a different held-out count")
    results = {"seeds": list(SEEDS), "n_held_out": len(held), "scores": {}, "vs_log10": {}}
    for arm, mode in {**BASE, **arms}.items():
        scores = []
        for seed in SEEDS:
            folder = RUNS / arm / f"seed{seed}"
            checkpoint = folder / "mf_two_param.pt"
            score = folder / SCORE
            print(f"KS_ARM: {arm}, seed={seed}, "
                  f"{'verify checkpoint' if checkpoint.is_file() else 'new run'}", flush=True)
            if not checkpoint.is_file():
                if arm in BASE or score.exists() or (folder / "training_log.json").exists():
                    raise RuntimeError(f"missing checkpoint; refusing to overwrite {folder}")
                train_two_param(cells, G.Config(device="cuda"), folder, steps=STEPS,
                                conditioning=mode, seed=seed, cuda_graph=True,
                                single_cell_batch=arm == "lhs_single_graph", max_ms_per_step=1.0)
            check_run(folder, arm, seed, cells)
            if not score.is_file() and arm not in BASE:
                print(f"KS_SCORE: {arm}, seed={seed}, {len(held)} cells, exact CPU OT", flush=True)
                exp.cmd_score(argparse.Namespace(design=arm, seed=seed, workers=workers,
                                                 kind="mf", heldout_json=str(HELD)))
            if score.stat().st_mtime < checkpoint.stat().st_mtime:
                raise RuntimeError(f"score predates checkpoint: {score}")
            scores.append(check_score(read(score), arm, seed, held))
        if arm in BASE:
            prior = old["log10"] if arm == "lhs" else old[arm]["means"]
            if len(prior) != len(scores) or not np.allclose(prior, scores, rtol=1e-10, atol=1e-12):
                raise ValueError(f"stored verdict does not match scores: {arm}")
        results["scores"][arm] = scores
        if arm != "lhs":
            results["vs_log10"][arm] = compare(scores, results["scores"]["lhs"])
        if arm == "physical_zscore":
            results["physical_vs_zscore"] = compare(scores, results["scores"]["zscore_grid_v2"])
        print(f"{arm}: {scores}, mean={np.mean(scores):.6f}", flush=True)
        if arm in NEW:
            dest = exp.OUT / f"{arm}_report.json"
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
            tmp.replace(dest)
            print(f"saved {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--through", choices=NEW, default="zscore_grid_v2")
    args = parser.parse_args()
    cells, held = split()
    arms = {}
    for arm, mode in NEW.items():
        arms[arm] = mode
        if arm == args.through:
            break
    print(f"LHS {len(cells)}, held {len(held)}, seeds {SEEDS}, {STEPS} replays/run")
    print(f"verify {list(BASE)}, then {list(arms)}; execute={args.execute}", flush=True)
    if not args.execute:
        return
    import fcntl
    with (exp.OUT / ".conditioning.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight()
        run(cells, held, args.workers, arms)


if __name__ == "__main__":
    main()
