"""Fourth wave: signed force check and paired 4/8/16-step sensitivity, no training."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cloud_round3 as t
from fullscale.generate import array_sha256

G, E, old = t.G, t.E, t.old
OUT = old.p5.OUT / "round4_v1"
R3 = "569dc3552d22540c21cf8e6f8bfa5e75def578ff616dc9be18bf3a7e66bde618"
SCORES = "47b67aad500c14b6aa702567418a71a44ddaf78eebed691241269b9b159c5e41"
LEVELS = ("coarse", "fine", "quarter")
ZONES = ("sigma_extrap", "corner")
SIGN_PAIRS = ((185., 1.15), (185., 8.3))
SEEDS = (88, 89, 90)
BRIDGE = 7_000_000
LIMIT_SECONDS = 7200


def pair_check():
    """One noiseless, shear-free update of the actual benchmark integrator."""
    rows = []
    for d in (0., G.DELTA/2, G.DELTA, 2*G.DELTA, 1.):
        x = np.array([[-d/2, 0., 0.], [d/2, 0., 0.]])
        radial = (G.CHI*(d*d-G.DELTA**2)/(8*math.pi*(d*d+G.DELTA**2)**2)
                  if d else 0.)
        for sign in (1, -1):
            y = old.simulate_with_noise(x, 0., 0., [np.zeros_like(x)], chi=sign*G.CHI,
                                        dt=1e-5, device="cpu")
            expected = x.copy()
            expected[:, 0] += sign*1e-5*radial*np.array([-1., 1.])
            np.testing.assert_allclose(y, expected.astype(np.float32), atol=1e-9, rtol=0)
            rows.append(dict(distance=d, sign=sign, velocity=sign*radial,
                             delta_separation=float(y[1, 0]-y[0, 0])-d))
    return rows


def quarter_noise(fine, seed):
    rng = np.random.default_rng(seed)
    result = []
    for z in fine:
        b = rng.standard_normal(z.shape)
        a, c = (z+b)/math.sqrt(2), (z-b)/math.sqrt(2)
        np.testing.assert_allclose((a+c)/math.sqrt(2), z, atol=1e-13, rtol=0)
        result.extend((a, c))
    return result


def baseline(folder):
    with (folder/"t34/detail.csv").open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if t.prev.digest(rows) != SCORES:
        raise ValueError("round3 scores changed")
    return {(r["key"], int(r["rep"]), int(r["seed"]), r["dt"], int(r["draw"])):
            {k:float(v) for k,v in r.items() if k not in ("key","region","sigma","mu","rep",
                                                          "seed","dt","metric","draw")}
            for r in rows if r["metric"] == "particle"}


def inputs():
    plan = t.read(t.OUT/"plan.json")
    finished = t.read(t.OUT/"round3_finished.json")
    prev = t.read(t.prev.OUT/"plan.json")
    manifest = t.read(t.prev.OUT/"simulations.json")
    if (not finished["complete"] or finished["protocol"] != R3 or t.prev.digest(plan) != R3
            or t.prev.digest(prev) != t.R2_PROTOCOL or t.prev.digest(manifest) != plan["references"]
            or prev["design"] != t.metrics.design()):
        raise ValueError("inconsistent frozen experiments")
    items = [(p, rep) for p in prev["design"] if p["sigma"] > 150 for rep in (0, 1)]
    return plan, prev, manifest, items


def saved_inputs(i, p, rep, manifest):
    src, coarse = t.cloud(p, rep, manifest)
    path = t.OUT/"fine"/f"{p['key']}_{rep}.npz"
    initial, fine = old._load_npz(path)
    if (not np.array_equal(initial, src) or t.read(path.with_suffix(".json")) !=
            dict(coarse=array_sha256(coarse), fine=array_sha256(fine),
                 bridge_seed=5_000_000+i, dt=G.DT/2)):
        raise ValueError(f"invalid frozen cloud: {path}")
    return src, coarse, fine


def reference_stats(src, refs, edges, brownian_mean, sigma):
    """Reference-only scores. Coupled RMS is an upper bound, not particle OT."""
    metrics = {}
    moments = [t.moments(x) for x in refs]
    base = src.mean(0, dtype=np.float64)
    for level, (c, r) in zip(LEVELS, moments):
        # Odd pair forces cancel. The terminal centroid recovers the integrated
        # shear factor up to final-coordinate rounding, not its individual steps.
        metrics.update({level+"_cx":float(c[0]), level+"_r":r,
                        level+"_mean_f":float((c[0]-base[0]-brownian_mean[0])/(sigma*G.FINAL_TIME))})
        np.testing.assert_allclose(c[1:]-base[1:], brownian_mean[1:], rtol=0, atol=2e-6)
    for j, tag in enumerate(("cf", "fq")):
        a, b = refs[j:j+2]
        delta = b.astype(np.float64)-a
        shift = delta.mean(0)
        metrics[tag+"_dx"] = float(shift[0])
        metrics[tag+"_center"] = float(np.linalg.norm(shift))
        metrics[tag+"_coupled_rms"] = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
        metrics[tag+"_hist16"] = E.solve(E.measure(a, edges, G.BINS),
                                         E.measure(b, edges, G.BINS))["w2"]
    return metrics


def score_seed(meta, refs, pred, edges, past, draw_seed, m=5000):
    """Reuse only verified particle scores; rebuild all histogram scores on one grid."""
    rng = np.random.default_rng(draw_seed)
    draws = [(rng.choice(len(refs[0]), m, replace=False), rng.choice(len(refs[0]), m, replace=False))
             for _ in range(3)]
    measures = {k:E.measure(x, edges, G.BINS) for k,x in pred.items()}
    centers = {k:t.moments(x)[0] for k,x in pred.items()}
    rows = []
    for label, ref in zip(LEVELS, refs):
        target = E.measure(ref, edges, G.BINS)
        c = t.moments(ref)[0]
        hist = {k:E.solve(target, v)["w2"] for k,v in measures.items()}
        dx = {k+"_dx":float(v[0]-c[0]) for k,v in centers.items()}
        rows.append(dict(meta, dt=label, metric="hist16", draw=-1, **hist, **dx))
        for n, (a,b) in enumerate(draws):
            x, y, z = ref[a], pred["direct"][b], pred["calibrated"][b]
            if label == "quarter":
                scores = t.oracle(x, y, z)
            else:
                scores = past[label, n]
                (cx, rx), (cy, ry), (cz, rz) = map(t.moments, (x,y,z))
                reconstructed = np.sum((cx-cy)**2)+(rx-ry)**2+rx*ry*scores["unit_shape"]**2
                np.testing.assert_allclose([rx, rz, np.sum((cx-cz)**2), reconstructed],
                                           [scores["ref_radius"], scores["predicted_radius"],
                                            scores["center_sq"], scores["direct"]**2],
                                           rtol=1e-6, atol=2e-7)
            rows.append(dict(meta, dt=label, metric="particle", draw=n, **scores))
    return rows


def run_case(i, p, rep, manifest, spec, models, prior, pool):
    src, coarse, fine = saved_inputs(i, p, rep, manifest)
    sigma, mu = p["sigma"], p["mu"]
    noise, halves = t.split_noise(src.shape, p["noise"][rep], 5_000_000+i)
    quarters = quarter_noise(halves, BRIDGE+i)
    mean_noise = np.sum([z.mean(0) for z in noise], axis=0)*math.sqrt(2*mu*G.DT)
    start = time.perf_counter()
    quarter = old.simulate_with_noise(src, sigma, mu, quarters, dt=G.DT/4)
    seconds = time.perf_counter()-start
    print(f"KS_SIM: {p['key']} rep={rep} 16 steps={seconds:.1f}s", flush=True)
    refs = (coarse, fine, quarter)
    preds = {}
    for seed, model in models.items():
        clouds = t.draw(model, src, p, spec)
        preds[seed] = {k:clouds[k] for k in ("direct","calibrated")}
    edges = t.common_edges(refs, preds)
    meta = dict(key=p["key"], sigma=sigma, mu=mu, region=p["region"], rep=rep)
    futures = []
    for seed, pred in preds.items():
        past = {(label,n):prior[p["key"],rep,seed,label,n] for label in LEVELS[:2] for n in range(3)}
        futures.append(pool.submit(score_seed, dict(meta, seed=seed), refs, pred, edges,
                                   past, 6_000_000+100*i+seed))
    stat = dict(meta, seconds=seconds, quarter_sha256=array_sha256(quarter),
                **reference_stats(src, refs, edges, mean_noise, sigma))
    sign_row = None
    if (sigma, mu) in SIGN_PAIRS:
        # Change only the force sign, never the benchmark, weights, or scoring grid.
        reverse = old.simulate_with_noise(src, sigma, mu, quarters, dt=G.DT/4, chi=-G.CHI)
        c, r = t.moments(quarter)
        u, v = t.moments(reverse)
        sign_row = dict(meta, benchmark_r=r, reversed_r=v, reversed_minus_benchmark_x=float(u[0]-c[0]),
                        hist16=E.score_pair(quarter, reverse, G.BINS)["w2"],
                        reversed_sha256=array_sha256(reverse))
    return dict(reference=stat, sign=sign_row, rows=[r for f in futures for r in f.result()])


def verify_case(case, p, rep):
    expected = {(s,dt,j) for s in SEEDS for dt in LEVELS for j in range(-1,3)}
    rows = case["rows"]
    if len(rows) != len(expected) or {(r["seed"],r["dt"],r["draw"]) for r in rows} != expected:
        raise ValueError("incomplete paired scores")
    if (case["sign"] is not None) != ((p["sigma"],p["mu"]) in SIGN_PAIRS):
        raise ValueError("wrong force-control design")
    for r in rows+[case["reference"]]+([case["sign"]] if case["sign"] else []):
        if r["rep"] != rep or any(r[k] != p[k] for k in ("key","sigma","mu","region")):
            raise ValueError("case identity mismatch")
    for r in rows:
        if r["metric"] != ("hist16" if r["draw"] == -1 else "particle"):
            raise ValueError("wrong metric")
        if r["metric"] == "particle":
            residual = (r["calibrated"]**2-r["optimal"]**2-r["center_sq"]
                        -(r["predicted_radius"]-r["optimal_radius"])**2)
            if abs(residual) > 1e-7:
                raise ValueError("invalid fixed-shape decomposition")


def summarize(rows, references):
    paired = {level+"_"+metric:t.paired([r for r in rows if r["dt"]==level and r["metric"]==metric])
              for level in LEVELS for metric in ("particle","hist16")}
    zones = {}
    for region in ZONES:
        ref = [r for r in references if r["region"] == region]
        means = {k:t.average(ref,k) for k in ref[0] if k.startswith(("cf_", "fq_"))}
        for level in LEVELS:
            sub = [r for r in rows if r["region"]==region and r["dt"]==level and r["metric"]=="hist16"]
            for name in ("direct_dx", "calibrated_dx"):
                means[level+"_"+name] = t.average(sub, name)
            means[level+"_mean_f"] = t.average(ref, level+"_mean_f")
        zones[region] = means
    new = paired["quarter_particle"]
    return dict(paired=paired, reference=zones,
                positive_shear_and_contrast=all(z["sigma_extrap"]["gain"]>0 and z["D"]>0
                                                 for z in [new["pooled"], *new["reps"]]),
                smaller_coupled_rms={k:v["fq_coupled_rms"]<v["cf_coupled_rms"] for k,v in zones.items()})


def main():
    import fcntl
    from fullscale.train import load_two
    if not os.path.samestat(os.fstat(9), (G.RESULTS/".research-wave.lock").stat()):
        raise RuntimeError("expected GPU queue lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    done = OUT/"round4_finished.json"
    if done.is_file() and t.read(done)["complete"]:
        print("KS_SKIP: round4 already complete", flush=True)
        return
    old.p5.queue.preflight()
    plan, prev, manifest, items = inputs()
    prior = baseline(t.OUT)
    pair_rows = pair_check()
    if shutil.disk_usage(OUT).free < 128*2**20:
        raise RuntimeError("need 128 MiB free")
    cells, _ = old.p5.manifest()
    if [c.key for c in cells] != prev["training"]:
        raise ValueError("training grid changed")
    models = {}
    for seed in SEEDS:
        key = f"mf{seed}"
        path = t.prev.checkpoints()[key]
        if hashlib.sha256(path.read_bytes()).hexdigest() != prev["hashes"][key]:
            raise ValueError(f"changed checkpoint: {key}")
        models[seed] = old.p5.model_for(cells, False, seed).eval()
    # Validate every input before spending GPU time on a partial experiment.
    for i,(p,rep) in enumerate(items):
        saved_inputs(i, p, rep, manifest)
    t.write(OUT/"code_version.json", dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],
                                                                         text=True).strip()))
    spec = dict(prior=R3, scores=SCORES, bridge_base=BRIDGE, seeds=SEEDS, sign_pairs=SIGN_PAIRS,
                dt=[G.DT,G.DT/2,G.DT/4], bins=G.BINS, m=5000, draws=3,
                primary="quarter particle: shear gain > 0 and D > 0 pooled and in both replicates",
                cases=[(p["key"],rep) for p,rep in items])
    t.prev.freeze(OUT/"plan.json",spec)
    protocol = t.prev.digest(spec)
    t.write(OUT/"pair_check.json",pair_rows)
    print(f"KS_STAGE: round4 verified 36 cases; protocol={protocol}", flush=True)
    rows, references, signs = [], [], []
    durations = []
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn")) as pool:
        for i,(p,rep) in enumerate(items):
            file = OUT/"cases"/f"{p['key']}_{rep}.json"
            if not file.exists():
                start = time.perf_counter()
                if start-started >= LIMIT_SECONDS:
                    raise RuntimeError("session budget reached; completed cases saved, resume explicitly")
                case = run_case(i,p,rep,manifest,plan["regressions"],models,prior,pool)
                verify_case(case,p,rep)
                t.write(file, dict(protocol=protocol,sha256=t.prev.digest(case),case=case))
                durations.append(time.perf_counter()-start)
            record = t.read(file)
            case = record["case"]
            if record["protocol"] != protocol or record["sha256"] != t.prev.digest(case):
                raise ValueError(f"stale or damaged result: {file}")
            verify_case(case,p,rep)
            rows.extend(case["rows"])
            references.append(case["reference"])
            if case["sign"]:
                signs.append(case["sign"])
            eta = f"{np.mean(durations)*(len(items)-i-1)/60:.1f} min" if durations else "cached"
            print(f"KS_PROGRESS: round4 {i+1}/{len(items)} ETA={eta}", flush=True)
    if (len(rows),len(references),len(signs)) != (1296,36,4):
        raise ValueError("round4 incomplete")
    result = summarize(rows,references)
    for name,data in (("detail",rows),("references",references),("sign",signs)):
        E.write_csv(OUT/f"{name}.csv",data)
    t.write(OUT/"summary.json",result)
    t.write(done, dict(complete=True, protocol=protocol, session_hours=(time.perf_counter()-started)/3600,
                       files={k:hashlib.sha256((OUT/k).read_bytes()).hexdigest() for k in
                              ("plan.json","pair_check.json","detail.csv","sign.csv","references.csv","summary.json")}))
    print("KS_DECISION: round4",json.dumps(result["paired"]["quarter_particle"]["pooled"]),flush=True)


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use python scripts/launch_research.py --round4")
    main()
