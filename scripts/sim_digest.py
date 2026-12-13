"""Print a digest of one simulated cloud, so two processes can be compared.

Run this from the shell twice and compare the digests. Agreement means the
simulator is deterministic *across processes* for a fixed initial cloud, noise
seed, torch build and device. That is the assumption behind reusing every metric
that was computed on a cloud which has since been regenerated: if the array is
reproducible, the metric does not need recomputing.

Typical use:

    python scripts/sim_digest.py --n 20000 > run1.json
    python scripts/sim_digest.py --n 20000 > run2.json
    # diff the two "digest" fields

Usage:
    python scripts/sim_digest.py --n 20000 --sigma 10 --mu 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream" / "MF-DeepParticle" / "deepparticle"))

from fullscale import grid as G  # noqa: E402
from twoparam.data import unit_ball  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--sigma", type=float, default=10.0)
    ap.add_argument("--mu", type=float, default=10.0)
    ap.add_argument("--noise-seed", type=int, default=1_234_567)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from training.protocol import simulate_original

    torch.set_num_threads(1)
    initial = unit_ball(a.n, 88)
    np.random.seed(a.noise_seed)
    torch.manual_seed(a.noise_seed)
    out = simulate_original(torch.from_numpy(initial), float(a.sigma), mu=float(a.mu),
                            chi=G.CHI, delta=G.DELTA, t=G.FINAL_TIME, dt=G.DT,
                            chunk=256, device=a.device).numpy().astype(np.float32)
    print(json.dumps({
        "n": a.n, "sigma": a.sigma, "mu": a.mu, "noise_seed": a.noise_seed,
        "device": a.device, "torch": torch.__version__,
        "initial_digest": hashlib.sha256(
            np.ascontiguousarray(initial.astype(np.float32)).tobytes()).hexdigest(),
        "digest": hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest(),
        "sum": float(out.astype(np.float64).sum()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
