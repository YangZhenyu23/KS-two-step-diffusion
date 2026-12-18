"""Consume completed pairs from jcp_paired_refs; resume per case, no GPU needed."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fullscale import evaluate as ev
from scripts.jcp_paired_refs import ARMS, OUT, SEEDS, N, log, read, sha, write

LEVELS = (4, 16)
M = 5000


def moments(x):
    center = np.mean(x, axis=0, dtype=np.float64)
    radius = np.sqrt(np.mean(np.sum((x-center)**2, axis=1)))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("invalid radius")
    return center, radius


def variants(x, case):
    c, r = moments(x)
    v = (x - c) / r
    goals = case["targets_xyzr"]
    out = {"MF": x}
    for level in LEVELS:
        out[f"R{level}"] = c + v * goals[f"B{level}"][3]
    for key, row in goals.items():
        out[key] = np.array(row[:3]) + v * row[3]
    assert set(out) == set(ARMS)
    return out


def score(seed, path, case, edges):
    import ot
    with np.load(path, allow_pickle=False) as f:
        ref = {i:f[f"ref{i}"].astype(float) for i in LEVELS}
        pred = variants(f[f"mf{seed}"].astype(float), case)
    rng = np.random.default_rng(case["draw_seed"] + seed)
    draws = [(rng.choice(N, M, replace=False), rng.choice(N, M, replace=False))
             for _ in range(3)]
    weights = np.full(M, 1./M)
    gaps, mass, checks = [], [], []
    def solve(a, b):
        ans = ev.solve(a, b)
        assert ans["primal_dual_gap_available"]
        gaps.append(ans["primal_dual_gap"])
        mass.append(ans["marginal_residual"])
        return ans
    hist = {k:ev.measure(v, edges, 16) for k, v in pred.items()}
    full = {k:moments(v) for k, v in pred.items()}
    raw_c, raw_r = full["MF"]
    tail = float(np.quantile((pred["MF"][:, 0]-raw_c[0])/raw_r, 0.99))
    rows = []
    for level, y in ref.items():
        center, radius = moments(y)
        ref99 = np.quantile((y[:, 0]-center[0])/radius, 0.99)
        h_ref = ev.measure(y, edges, 16)
        for key in ARMS:
            c, r = full[key]
            rows.append(dict(seed=seed, level=level, arm=key, draw=-1,
                             w2=solve(h_ref, hist[key])["w2"],
                             dx=c[0]-center[0], dr=r-radius,
                             center_sq=float(np.sum((c-center)**2)),
                             q99_abs=abs(tail-ref99)))
        for d, (a, b) in enumerate(draws):
            ref_sub, raw = y[a], pred["MF"][b]
            c, r = moments(ref_sub)
            m, t = moments(raw)
            h = solve(((ref_sub-c)/r, weights), ((raw-m)/t, weights))["w2_squared"]
            assert 0 <= h <= 2
            best_r = r * (1-h/2)
            floor2 = r*r*(h-h*h/4)
            for key in ARMS:
                sample = pred[key][b]
                loc, scale = moments(sample)
                center_sq = float(np.sum((loc-c)**2))
                opt_scale_sq = (scale-best_r)**2
                w2_sq = center_sq + (scale-r)**2 + scale*r*h
                assert abs(w2_sq-center_sq-opt_scale_sq-floor2) < 1e-11
                if seed == SEEDS[0] and d == 0 and key == "A16":
                    direct = solve((ref_sub, weights), (sample, weights))["w2"]
                    checks.append(abs(direct-np.sqrt(w2_sq)))
                    assert checks[-1] < 2e-5
                rows.append(dict(seed=seed, level=level, arm=key, draw=d,
                                 w2=np.sqrt(w2_sq), h=h, floor=np.sqrt(floor2),
                                 center_sq=center_sq, opt_scale_sq=opt_scale_sq))
    return dict(rows=rows, direct_checks=checks, solves=len(gaps),
                max_gap=max(gaps), max_mass_error=max(mass), pot=ot.__version__)


def process(case, protocol, version, pool):
    key = case["key"]
    dest = OUT / "scores" / (key + ".json")
    path = OUT / "clouds" / (key + ".npz")
    info = read(path.with_suffix(".json"))
    assert info["protocol"] == protocol and info["sha256"] == sha(path)
    if dest.exists():
        data = read(dest)
        assert data["protocol"] == protocol and data["source"] == info["sha256"]
        assert data["version"] == version
        return
    start = time.perf_counter()
    bounds = []
    with np.load(path, allow_pickle=False) as f:
        for i in LEVELS:
            x = f[f"ref{i}"].astype(float)
            bounds.append(np.array([x.min(0), x.max(0)]))
        for seed in SEEDS:
            for x in variants(f[f"mf{seed}"].astype(float), case).values():
                bounds.append(np.array([x.min(0), x.max(0)]))
    edges = ev.shared_edges(bounds, 16)
    futures = [pool.submit(score, seed, path, case, edges) for seed in SEEDS]
    records = [f.result() for f in futures]
    rows = [row for rec in records for row in rec["rows"]]
    checks = [v for rec in records for v in rec["direct_checks"]]
    assert len(rows) == 320 and len(checks) == 2
    write(dest, dict(key=key, protocol=protocol, version=version, source=info["sha256"],
                     seconds=time.perf_counter()-start, edges=np.array(edges).tolist(),
                     pot=records[0]["pot"], solves=sum(r["solves"] for r in records),
                     max_gap=max(r["max_gap"] for r in records),
                     max_mass_error=max(r["max_mass_error"] for r in records),
                     direct_checks=checks, rows=rows))
    log("SCORED", key, round(time.perf_counter()-start, 2), "s")


def main():
    spec = read(OUT / "plan.json")
    protocol = sha(OUT / "plan.json")
    version = sha(Path(__file__))
    assert spec["seeds"] == list(SEEDS) and spec["arms"] == list(ARMS)
    (OUT/"scores").mkdir(exist_ok=True)
    log("SCORE QUEUE", protocol, version)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for case in spec["cases"]:
            path = OUT / "clouds" / (case["key"]+".json")
            while not path.is_file():
                time.sleep(5)
            process(case, protocol, version, pool)
    write(OUT / "scores_done.json", dict(protocol=protocol, version=version,
          files={r["key"]:sha(OUT / "scores" / (r["key"]+".json")) for r in spec["cases"]}))
    log("SCORES DONE")


if __name__ == "__main__":
    if os.name == "nt":
        import msvcrt
        lock = (OUT / "scorer.tmp").open("a+b")
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    main()
