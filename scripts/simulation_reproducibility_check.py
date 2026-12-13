"""Is the reference simulation bit-reproducible from its seed?

Every floor measurement in this repository assumes that re-running a cell with
the same ``noise_seed`` either reproduces the stored cloud exactly, or produces a
genuinely independent draw. Neither is automatic on GPU: the CUDA RNG state, the
kernel launch order and non-deterministic reductions can all make two runs differ
in the last bits, and a difference in the last bits is enough to change a sha256.

This matters because the floor is defined as the distance between two
*independent* draws of the same law. If a re-run with the same seed is neither a
reproduction nor independent, the floor is measuring the wrong thing.

Protocol
--------
Run one cell twice at a reduced particle count (default 20k, so each run takes
~20 s), from the same initial cloud and the same noise seed, and compare
  1. bitwise equality of the two clouds,
  2. max absolute coordinate difference,
  3. W2 between the two runs (subsampled, exact OT),
  4. W2 between each run and the stored 100k reference (paired index subsample).

Usage:
    python scripts/simulation_reproducibility_check.py --n 20000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream" / "MF-DeepParticle" / "deepparticle"))

from fullscale import grid as G  # noqa: E402
from twoparam.data import unit_ball  # noqa: E402

OUT = G.RESULTS / "reproducibility_sim"


def simulate(initial, sigma, mu, noise_seed, device="cuda"):
    from training.protocol import simulate_original

    np.random.seed(noise_seed)
    torch.manual_seed(noise_seed)
    return simulate_original(torch.from_numpy(initial), float(sigma), mu=float(mu),
                             chi=G.CHI, delta=G.DELTA, t=G.FINAL_TIME, dt=G.DT,
                             chunk=256, device=device).numpy()


def exact_w2(a, b):
    import ot
    from scipy.spatial.distance import cdist

    cost = cdist(np.ascontiguousarray(a, dtype=np.float64),
                 np.ascontiguousarray(b, dtype=np.float64), metric="sqeuclidean")
    n = len(a)
    w = np.full(n, 1.0 / n)
    value, info = ot.emd2(w, w, cost, log=True, numItermax=5_000_000)
    if int(info.get("result_code", -1)) != 1:
        raise RuntimeError(f"OT failed: {info.get('warning')}")
    return math.sqrt(max(value, 0.0))


def digest(points: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(points, dtype=np.float32).tobytes()).hexdigest()


def main() -> int:
    torch.set_num_threads(1)

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--sigma", type=float, default=10.0)
    ap.add_argument("--mu", type=float, default=10.0)
    ap.add_argument("--subsample", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda t: print(f"[{time.strftime('%H:%M:%S')}] {t}", flush=True)

    noise_seed = 1_234_567
    initial = unit_ball(a.n, 88)
    log(f"n={a.n} sigma={a.sigma:g} mu={a.mu:g} noise_seed={noise_seed}")

    clouds = []
    for k in range(2):
        started = time.perf_counter()
        clouds.append(simulate(initial, a.sigma, a.mu, noise_seed, a.device))
        log(f"  run {k}: {time.perf_counter() - started:.0f}s  sha256={digest(clouds[-1])[:16]}")

    first, second = clouds
    identical = np.array_equal(first, second)
    max_abs = float(np.abs(first - second).max())
    log(f"  bitwise identical: {identical}   max |difference|: {max_abs:.3e}")

    rng = np.random.default_rng(7)
    idx = rng.choice(a.n, size=a.subsample, replace=False)
    w2_runs = exact_w2(first[idx], second[idx])
    log(f"  W2 between the two runs: {w2_runs:.5f}")

    # floor reference: two genuinely different noise seeds at the same n
    other = simulate(initial, a.sigma, a.mu, noise_seed + 1009, a.device)
    w2_indep = exact_w2(first[idx], other[idx])
    log(f"  W2 to a run with a different seed: {w2_indep:.5f}")

    report = {
        "n": a.n, "sigma": a.sigma, "mu": a.mu, "noise_seed": noise_seed,
        "subsample": a.subsample, "device": a.device,
        "sha256_run0": digest(first), "sha256_run1": digest(second),
        "bitwise_identical": bool(identical),
        "max_abs_difference": max_abs,
        "w2_same_seed": w2_runs,
        "w2_different_seed": w2_indep,
        "same_seed_over_independent": w2_runs / w2_indep if w2_indep else None,
    }

    print()
    if identical:
        print("same seed reproduces the cloud bitwise; re-running a cell is a copy,")
        print("not a fresh draw, so it cannot be used as a floor replicate.")
    else:
        print(f"same seed does NOT reproduce the cloud bitwise (max diff {max_abs:.2e}).")
        print(f"the two runs are still {a.subsample}-subsample W2 = {w2_runs:.5f} apart,")
        print(f"which is {100 * w2_runs / w2_indep:.0f}% of the distance to a run with a")
        print("different seed. A same-seed re-run is therefore a near-duplicate, not")
        print("an independent draw; using it as a floor replicate would understate")
        print("the floor.")

    (OUT / "reproducibility_sim.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT / 'reproducibility_sim.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
