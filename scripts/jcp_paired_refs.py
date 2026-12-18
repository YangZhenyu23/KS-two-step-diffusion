"""Frozen phases 1+2: paired 4/16-step references and five one-call MF predictions.

Run from the project root with the GPU environment. Run jcp_paired_scores.py in
parallel. Files are published atomically. Neither script trains a network.
"""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import independent_centroid_audit as base
from scripts.jcp_revision_budget import GRID

OUT = base.ROOT / "paired_revision_v1"
P5 = (ROOT / "cloud-archive/bitahub-20261216-182015/results/fullscale"
      / "sensitivity_experiment/p5_extrapolation_v1")
SEEDS = (88, 89, 90, 91, 92)
ARMS = ("MF", "R4", "R16", "B4", "B16", "P9", "A4", "A16")
N = 100000


def log(*parts):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *parts, flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def checkpoint(seed):
    return P5 / "direct" / f"seed{seed}" / "mf_two_param.pt"


def fit_targets(train, query):
    """All coefficients use only the archived 45 train labels."""
    x, z = base.design(train), base.design(query)
    def ridge(x, y):
        penalty = np.eye(x.shape[1]) * 0.001
        penalty[0, 0] = 0.
        return np.linalg.solve(x.T @ x + penalty, x.T @ y)

    def nine(x):
        return np.column_stack([x, x[:, 3:4]**2 * x[:, :3]])

    def prior(rows):
        return np.sqrt(0.6 + 0.12 * base.column(rows, "mu"))

    coeff, target = {}, {}
    free = base.anchor(query, 16)
    for level in (4, 16):
        c = np.column_stack([base.column(train, f"c{level}_{k}") for k in "xyz"])
        y = np.column_stack([c, np.log(base.column(train, f"r{level}")/prior(train))])
        b = ridge(x, y)
        a = base.fit(train, level, True)
        coeff[f"B{level}"] = b.tolist()
        coeff[f"A{level}_x"] = a.tolist()
        pred = z @ b
        pred[:, 3] = prior(query) * np.exp(pred[:, 3])
        target[f"B{level}"] = pred.copy()
        pred[:, 0] = free + z @ a
        target[f"A{level}"] = pred.copy()
    p = ridge(nine(x), base.column(train, "c16_x"))
    coeff["P9_x"] = p.tolist()
    target["P9"] = target["B16"].copy()
    target["P9"][:, 0] = nine(z) @ p
    for i, row in enumerate(query):
        row["targets_xyzr"] = {key: v[i].tolist() for key, v in target.items()}
    return coeff


def plan():
    from scripts import cloud_overnight as old
    from fullscale.grid import full_grid
    data = base.ROOT
    prev = read(data / "round2_v1/plan.json")
    tfile = data / "round6_v1/training_moments.csv"
    hashes = read(data / "round6_v1/round6_finished.json")["files"]
    assert sha(tfile) == hashes[tfile.name]
    train = base.load("round6_v1/training_moments.csv")
    assert len(train) == 45 and [r["key"] for r in train] == prev["training"]
    previous = {(c.sigma, c.mu) for c in full_grid()}
    for rows in (prev["design"], old.confirm.probes(), old.blind_design(),
                 old.boundary_design(), old.transfer_design()):
        previous.update((r["sigma"], r["mu"]) for r in rows)
    assert len(GRID) == 12 and not GRID.intersection(previous)
    weights = {str(seed): sha(checkpoint(seed)) for seed in SEEDS}
    assert all(weights[str(s)] == prev["hashes"][f"mf{s}"] for s in SEEDS)
    cases = []
    for k, (s, m) in enumerate(sorted(GRID)):
        for rep in (0, 1):
            i = 2*k + rep
            cases.append(dict(key=f"p{k:02}_{rep}", sigma=s, mu=m, rep=rep,
                              region="joint" if m > 4 else "shear",
                              initial=12000000+i, noise=13000000+i,
                              bridge8=14000000+i, bridge16=15000000+i,
                              draw_seed=16000000+i*100))
    coeff = fit_targets(train, cases)
    return dict(version=1, n=N, horizon=0.02, chi=16*np.pi, delta=0.1, chunk=256,
                levels=[4, 16], seeds=list(SEEDS), arms=list(ARMS), cases=cases,
                weights=weights, training_sha256=sha(tfile), coefficients=coeff,
                targets="R4/R16 keep MF center. A4/A16 retain respective B y,z,r, "
                        "replace x by free16 + same-level interaction residual fit. "
                        "P9 retains B16 y,z,r and uses an x-only 3x3 tensor polynomial. "
                        "All predictions fixed across both reference levels.",
                primary="joint 16-step mean particle W2: A16 versus B16",
                secondary="A4 vs B4, R4, R16 and B16; B16 vs B4 and MF; "
                          "P9 vs A16; shear-only sensitivity; 4 vs 16 gains",
                score="3 draws per seed, default_rng(draw_seed+seed), 5000 without "
                      "replacement per cloud, independent index vectors reused across levels and arms. "
                      "One normalized exact OT per draw and level, check by direct OT on "
                      "seed 88 draw 0 for both levels on each path. Single shared 16^3 histogram "
                      "box per path across levels, arms and seeds. Full-cloud axial RMSE, "
                      "radius RMSE, standardized axial q99 absolute error. Equal weights "
                      "within region, gain=1-ratio of means, paired 2SE over five seed means.",
                code={f: sha(ROOT/f) for f in (
                    "scripts/jcp_paired_refs.py", "scripts/independent_centroid_audit.py",
                    "scripts/cloud_round3.py", "scripts/cloud_round4.py", "scripts/cloud_overnight.py",
                    "fullscale/generate.py", "fullscale/model.py", "fullscale/evaluate.py")})


def simulate(case, nets, protocol):
    import torch
    from fullscale.generate import unit_ball, array_sha256
    from fullscale.model import sample_two_param
    from scripts import cloud_round4 as r4
    key, s, mu = case["key"], case["sigma"], case["mu"]
    folder = OUT / "clouds"
    marker = folder / (key + ".json")
    path = folder / (key + ".npz")
    if marker.exists():
        saved = read(marker)
        assert saved["protocol"] == protocol and saved["sha256"] == sha(path)
        return
    src = unit_ball(N, case["initial"]).astype(np.float32)
    coarse, half = r4.t.split_noise(src.shape, case["noise"], case["bridge8"])
    fine = r4.quarter_noise(half, case["bridge16"])
    for j, noise in enumerate(coarse):
        np.testing.assert_allclose(sum(fine[4*j:4*j+4])/2, noise, rtol=0, atol=2e-13)
    clouds = {"initial": src}
    times = {}
    for level, increments in [(4, coarse), (16, fine)]:
        log("START", key, s, mu, level)
        start = time.perf_counter()
        ref = r4.old.simulate_with_noise(src, s, mu, increments, dt=0.02/level,
                                         chi=16*np.pi, delta=0.1, chunk=256, device="cuda")
        times[str(level)] = time.perf_counter() - start
        assert ref.shape == (N, 3) and np.isfinite(ref).all()
        transverse = src[:, 1:].mean(axis=0, dtype=float) + np.sqrt(2*mu*0.005)*sum(
            z[:, 1:].mean(axis=0) for z in coarse)
        np.testing.assert_allclose(ref[:, 1:].mean(axis=0, dtype=float), transverse,
                                   rtol=0, atol=2e-6)
        clouds[f"ref{level}"] = ref
        log("SIM", key, level, round(times[str(level)], 2), "s")
    for seed, net in nets.items():
        y = sample_two_param(net, torch.from_numpy(src), s, mu).numpy()
        assert y.shape == (N, 3) and np.isfinite(y).all()
        clouds[f"mf{seed}"] = y
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **clouds)
    tmp.replace(path)
    write(marker, dict(key=key, protocol=protocol, seconds=times, sha256=sha(path),
                       hashes={k: array_sha256(a) for k, a in clouds.items()}))


def main():
    import torch
    from fullscale.train import load_two
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(1)
    (OUT / "clouds").mkdir(parents=True, exist_ok=True)
    manifest = OUT / "plan.json"
    spec = plan()
    if manifest.exists():
        assert read(manifest) == spec, "Frozen design or inputs changed"
    else:
        write(manifest, spec)
    protocol = sha(manifest)
    log("FROZEN", protocol, torch.cuda.get_device_name(0))
    nets = {}
    for seed in SEEDS:
        net, payload = load_two(checkpoint(seed), "cuda")
        assert payload["seed"] == seed and payload["step"] == 1440000
        assert payload["cells"] == read(base.ROOT/"round2_v1/plan.json")["training"]
        nets[seed] = net
    start = time.perf_counter()
    for i, case in enumerate(spec["cases"], 1):
        simulate(case, nets, protocol)
        log("SAVED", i, "/ 24", case["key"], "elapsed", round(time.perf_counter()-start))
    write(OUT/"references_done.json", dict(protocol=protocol, device=torch.cuda.get_device_name(0),
          torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
          files={c["key"]:sha(OUT/"clouds"/(c["key"]+".json")) for c in spec["cases"]}))
    log("DONE")


if __name__ == "__main__":
    if os.name == "nt":
        import msvcrt
        OUT.mkdir(exist_ok=True)
        lock = (OUT / "generator.tmp").open("a+b")
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            lock.close()
