"""T1–T4: sensitivity, crossed radius regressions and paired discretization checks."""
from __future__ import annotations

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
from scripts import cloud_round2 as prev, round2_metrics as metrics
from fullscale import grid as G, evaluate as E

old = prev.old
read, write = prev.read, prev.write
OUT = old.p5.OUT / "round3_v1"
R2_PROTOCOL = "d718a14502dd34ae745600d7e774977b0f069d2b453da5c9aaf88aee3ae95890"
ARMS = ("direct", "log_abs", "phys_abs", "log_res", "calibrated",
        "log_abs_fixed", "log_res_fixed")


def average(rows, key):
    return float(np.mean([r[key] for r in rows]))


def contrast(rows, baseline="direct", candidate="calibrated"):
    """Balanced cells and repeats; ratios of means, not means of ratios."""
    result = {}
    for zone in ("sigma_extrap", "corner", "combined"):
        part = [r for r in rows if (r["region"] in ("sigma_extrap", "corner") if zone == "combined"
                                    else r["region"] == zone)]
        b, c = average(part, baseline), average(part, candidate)
        result[zone] = dict(baseline=b, candidate=c, gain=1-c/b, delta=b-c)
    a, b = result["sigma_extrap"], result["corner"]
    result.update(D=a["gain"]-b["gain"], absolute=a["delta"]-b["delta"])
    return result


def paired(rows):
    by_seed = {str(s): contrast([r for r in rows if r["seed"] == s])
               for s in sorted({r["seed"] for r in rows})}
    d = np.array([x["D"] for x in by_seed.values()])
    return dict(pooled=contrast(rows), seeds=by_seed,
                reps=[contrast([r for r in rows if r["rep"] == i]) for i in (0, 1)],
                mean=float(d.mean()), paired_2se=float(2*d.std(ddof=1)/math.sqrt(len(d))))


def audit(design, done):
    folder = prev.OUT / "factorial36"
    rows = []
    for p in design:
        for rep in (0, 1):
            data = read(folder / f"{p['key']}_{rep}.json")
            group = data["rows"]
            expected = {(s, arm) for s in old.SEEDS_5
                        for arm in (metrics.MF+metrics.DP if s in old.SEEDS_3 else metrics.MF)}
            if (data["protocol"] != R2_PROTOCOL or prev.digest(group) != data["sha256"]
                    or len(group) != len(expected) or {(r["seed"], r["model"]) for r in group} != expected
                    or any(r["rep"] != rep or any(r[k] != p[k] for k in ("key","sigma","mu","region"))
                           or abs(sum(r[k] for k in prev.transport.PARTS)-r["w2"]**2) > 1e-8 for r in group)):
                raise ValueError(f"round2 record mismatch: {p['key']} rep{rep}")
            rows.extend(group)
    with (folder / "detail.csv").open(encoding="utf-8", newline="") as stream:
        detail = list(csv.DictReader(stream))
    if len(detail) != 3384 or len(rows) != len(detail) or any(
            any(str(r[k]) != line[k] for k in r) for r, line in zip(rows, detail)):
        raise ValueError("round2 detail.csv differs from saved cells")
    if prev.digest(metrics.regional_test(rows)) != prev.digest(done["regional"]):
        raise ValueError("round2 regional result not reproduced")
    stats = metrics.summarize(rows)
    ext = metrics.compare(stats, "direct", "calibrated", "external")
    if abs(ext["gain"]-done["external"]["calibrated_vs_direct"]["gain"]) > 1e-10:
        raise ValueError("round2 external mean mismatch")
    pairs = {}
    for r in rows:
        if r["model"] in ("direct", "calibrated"):
            meta = {k:r[k] for k in ("key", "sigma", "mu", "region", "seed", "rep")}
            pairs.setdefault((r["key"],r["rep"],r["seed"]), meta)[r["model"]] = r["w2"]
    vals = list(pairs.values())
    influence = {f"omit_{axis}_{level}": contrast([r for r in vals if r[axis] != level])
                 for axis, levels in (("sigma", metrics.SIGMAS[3:]), ("mu", metrics.MUS)) for level in levels}
    per_cell = []
    for p in design:
        group = [r for r in vals if r["key"] == p["key"]]
        b, c = average(group, "direct"), average(group, "calibrated")
        per_cell.append(dict(key=p["key"], sigma=p["sigma"], mu=p["mu"], region=p["region"],
                             direct=b, calibrated=c, delta=b-c, gain=1-c/b))
    E.write_csv(OUT / "t1_cells.csv", per_cell)
    thresholds = {z: {key: metrics.compare(stats, "direct", "calibrated", z, key)
                      for key in ("w2", "p90", "worst10")} for z in stats["direct"]}
    write(OUT / "t1_audit.json", dict(records=len(rows), influence=influence, metrics=thresholds,
                                      regional=paired(vals), matched3=paired([r for r in vals if r["seed"] in old.SEEDS_3]),
                                      previous_sensitivity=read(prev.OUT / "r5_sensitivity.json"),
                                      latency=read(prev.OUT / "r3_latency.json")))
    print("KS_SCORE: T1 verified 3384 records; omit sigma=215", influence["omit_sigma_215.0"], flush=True)


def regressions(cells, centers, radii):
    from fullscale import scale_shape as ss
    x = np.stack([metrics.basis(c.sigma,c.mu) for c in cells])
    features, b = zip(*(ss.features(c.sigma,c.mu) for c in cells))
    prior = np.array(b)
    y = np.log(radii.astype(np.float64))
    def fit(matrix, response):
        return np.linalg.solve(matrix.T@matrix + 1e-3*np.diag([0,1,1,1,1,1]), matrix.T@response)
    return dict(physical=ss.fit(cells, centers, radii),
                plain=metrics.fit_plain(cells, centers, radii).tolist(),
                log_res=fit(x, y-np.log(prior)).tolist(), phys_abs=fit(np.array(features), y).tolist())


def draw(model, source, p, spec):
    import torch
    from fullscale import scale_shape as ss
    from fullscale.model import sample_two_param
    s, m = p["sigma"], p["mu"]
    raw = sample_two_param(model, torch.from_numpy(source), s, m)
    u = ss.normalize(raw[None])[0][0]
    center, _ = ss.predict(spec["physical"], s, m)
    f, prior = ss.features(s, m)
    x = metrics.basis(s, m)
    plain = x @ np.array(spec["plain"])
    a = math.exp(plain[3])
    b = math.exp(np.dot(f,spec["phys_abs"]))
    c = prior*math.exp(x @ spec["log_res"])
    def restored(location, radius):
        return (u*radius+u.new_tensor(location)).numpy()
    return dict(direct=raw.numpy(), log_abs=restored(plain[:3],a), phys_abs=restored(center,b),
                log_res=restored(plain[:3],c), calibrated=ss.restore(u,spec["physical"],s,m).numpy(),
                log_abs_fixed=restored(center,a), log_res_fixed=restored(center,c))


def cloud(p, rep, manifest):
    from fullscale.generate import unit_ball, array_sha256
    key = f"{p['key']}_rep{rep}"
    src, ref = old._load_npz(prev.OUT / "clouds" / f"{key}.npz")
    if (not np.array_equal(src, unit_ball(G.N_PARTICLES, p["initial"][rep]).astype(np.float32))
            or array_sha256(ref) != manifest[key]["reference_sha256"]):
        raise ValueError(f"bad round2 reference: {key}")
    return src, ref


def common_edges(refs, clouds):
    bounds = [np.stack((x.min(0),x.max(0))) for x in
              [*refs, *(x for group in clouds.values() for x in group.values())]]
    return E.shared_edges(bounds, G.BINS)


def moments(x):
    x = x.astype(np.float64, copy=False)
    c = x.mean(0)
    r = math.sqrt(float(np.mean(np.sum((x-c)**2, axis=1))))
    if r <= 0:
        raise ValueError("zero radius")
    return c, r


def score_t2(meta, ref, preds, edges):
    target = E.measure(ref, edges, G.BINS)
    center, radius = moments(ref)
    rows = []
    for name, x in preds.items():
        c, r = moments(x)
        rows.append(dict(meta, model=name, w2=E.solve(target, E.measure(x, edges, G.BINS))["w2"],
                         radius_sq=(r-radius)**2, center_sq=float((c-center)@(c-center))))
    return rows


def report_t2(rows):
    output = {}
    for z in (*old.ZONES_4, "all", "external"):
        group = [r for r in rows if z in ("all",r["region"]) or
                 (z == "external" and r["region"] != "interpolation")]
        results = {}
        for name in ARMS:
            subset = [r for r in group if r["model"] == name]
            results[name] = dict(w2=average(subset,"w2"), radius_rmse=math.sqrt(average(subset,"radius_sq")),
                                 center_rmse=math.sqrt(average(subset,"center_sq")),
                                 by_seed=[average([r for r in subset if r["seed"] == s],"w2") for s in old.SEEDS_5])
        contrasts = {}
        for b, c in (("log_abs","log_res"), ("phys_abs","calibrated"), ("log_abs_fixed","phys_abs"),
                     ("log_res_fixed","calibrated"), ("direct","calibrated")):
            d = np.array(results[b]["by_seed"])-results[c]["by_seed"]
            contrasts[f"{c}_vs_{b}"] = dict(delta=float(d.mean()), paired_2se=float(2*d.std(ddof=1)/math.sqrt(len(d))),
                                              wins=int((d>0).sum()))
        output[z] = dict(models=results, contrasts=contrasts)
    return output


def split_noise(shape, coarse_seed, bridge_seed):
    """Reproduce simulate_original's RandomState stream, then split each increment conditionally."""
    rng = np.random.RandomState(coarse_seed)
    bridge = np.random.default_rng(bridge_seed)
    coarse, fine = [], []
    for _ in range(round(G.FINAL_TIME/G.DT)):
        z, b = rng.normal(size=shape), bridge.standard_normal(shape)
        coarse.append(z)
        fine.extend([(z+b)/math.sqrt(2), (z-b)/math.sqrt(2)])
    return coarse, fine


def fine_reference(p, rep, source, coarse, bridge_seed):
    from fullscale.generate import array_sha256
    folder = OUT / "fine"
    path = folder / f"{p['key']}_{rep}.npz"
    info = path.with_suffix(".json")
    meta = dict(coarse=array_sha256(coarse), bridge_seed=bridge_seed, dt=G.DT/2)
    if info.exists():
        init, fine = old._load_npz(path)
        if not np.array_equal(init, source) or read(info) != dict(meta, fine=array_sha256(fine)):
            raise ValueError(f"bad cached fine cloud {path}")
        return fine
    full, half = split_noise(source.shape, p["noise"][rep], bridge_seed)
    replay = old.simulate_with_noise(source, p["sigma"], p["mu"], full)
    np.testing.assert_allclose(replay, coarse, rtol=1e-6, atol=1e-6)
    fine = old.simulate_with_noise(source, p["sigma"], p["mu"], half, dt=G.DT/2)
    sha = old._save_cloud(path, source, fine, meta)
    write(info, dict(meta, fine=sha))
    return fine


def oracle(ref, raw, calibrated):
    """One matched empirical sample. The oracle may see the reference, prediction never does."""
    ref, raw, calibrated = [x.astype(np.float64) for x in (ref,raw,calibrated)]
    weights = np.full(len(ref), 1./len(ref))
    c, r = moments(ref)
    m, a = moments(raw)
    n, b = moments(calibrated)
    h = E.solve(((ref-c)/r,weights), ((raw-m)/a,weights))["w2_squared"]
    def value(center, radius):
        return math.sqrt(float((center-c)@(center-c)) + (r-radius)**2 + r*radius*h)
    best = r*max(0., 1-h/2)
    actual = E.solve((ref,weights), (calibrated,weights))["w2"]
    if abs(actual-value(n,b)) > 2e-5:
        raise ValueError("calibration changed unit shape beyond float32 tolerance")
    return dict(direct=value(m,a), calibrated=actual, true_moments=value(c,r), optimal=value(c,best),
                unit_shape=math.sqrt(h), optimal_radius=best, ref_radius=r, predicted_radius=b,
                center_sq=float((n-c)@(n-c)), radius_sq=(r-b)**2, shape_sq=r*b*h)


def score_pair(meta, refs, preds, edges, rng_seed, m=5000):
    rng = np.random.default_rng(rng_seed)
    draws = [(rng.choice(len(refs[0]), m, replace=False), rng.choice(len(refs[0]), m, replace=False))
             for _ in range(3)]
    rows = []
    for label, ref in zip(("coarse", "fine"), refs):
        target = E.measure(ref, edges, G.BINS)
        hist = {k:E.solve(target, E.measure(preds[k],edges,G.BINS))["w2"] for k in ("direct","calibrated")}
        rows.append(dict(meta, dt=label, metric="hist16", draw=-1, **hist))
        for index, (i,j) in enumerate(draws):
            result = oracle(ref[i], preds["direct"][j], preds["calibrated"][j])
            rows.append(dict(meta, dt=label, metric="particle", draw=index, **result))
    return rows


def paired_report(rows):
    checks, limits = {}, {}
    for label in ("coarse", "fine"):
        for measure in ("hist16", "particle"):
            group = [r for r in rows if r["dt"] == label and r["metric"] == measure]
            checks[label+"_"+measure] = paired(group)
            if measure == "particle":
                limits[label] = {}
                for zone in ("sigma_extrap", "corner"):
                    part = [r for r in group if r["region"] == zone]
                    means = {k:average(part,k) for k in ("direct","calibrated","true_moments","optimal",
                                                         "unit_shape","center_sq","radius_sq","shape_sq")}
                    means["remaining_gap"] = means["calibrated"]-means["optimal"]
                    limits[label][zone] = means
    return dict(oracle=limits, sensitivity=checks,
                all_positive=all(x["pooled"]["D"]>0 and x["pooled"]["combined"]["gain"]>0
                                 for x in checks.values()))


def run_stage(pool, design, models, spec, manifest, protocol, coupled):
    name = "t34" if coupled else "t2"
    items = [(p,rep) for p in design if not coupled or p["sigma"] > 150 for rep in (0,1)]
    seeds = old.SEEDS_3 if coupled else old.SEEDS_5
    rows = []
    started = time.perf_counter()
    for i,(p,rep) in enumerate(items):
        path = OUT / name / f"{p['key']}_{rep}.json"
        if not path.exists():
            src, ref = cloud(p, rep, manifest)
            refs = [ref]
            if coupled:
                refs.append(fine_reference(p, rep, src, ref, 5000000+i))
            preds = {s:draw(models[s],src,p,spec) for s in seeds}
            if coupled:
                preds = {s:{k:vals[k] for k in ("direct","calibrated")} for s,vals in preds.items()}
            edges = common_edges(refs,preds)
            futures = []
            for s in seeds:
                meta = dict(key=p["key"], sigma=p["sigma"], mu=p["mu"], region=p["region"], rep=rep, seed=s)
                if coupled:
                    job = pool.submit(score_pair, meta, refs, preds[s], edges, 6000000+100*i+s)
                else:
                    job = pool.submit(score_t2, meta, ref, preds[s], edges)
                futures.append(job)
            group = [r for job in futures for r in job.result()]
            write(path, dict(protocol=protocol, rows=group, sha256=prev.digest(group)))
        saved = read(path)
        group = saved["rows"]
        if (saved["protocol"] != protocol or saved["sha256"] != prev.digest(group)
                or len(group) != len(seeds)*(8 if coupled else len(ARMS))
                or any(r["key"] != p["key"] or r["rep"] != rep for r in group)):
            raise ValueError(f"stale result: {path}")
        rows.extend(group)
        print(f"KS_PROGRESS: {name} {i+1}/{len(items)} seconds={time.perf_counter()-started:.1f}", flush=True)
    E.write_csv(OUT / name / "detail.csv", rows)
    return rows


def main():
    import fcntl
    if not os.path.samestat(os.fstat(9), (G.RESULTS/".research-wave.lock").stat()):
        raise RuntimeError("expected GPU queue lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    OUT.mkdir(parents=True,exist_ok=True)
    finished = OUT / "round3_finished.json"
    if finished.exists() and read(finished)["complete"]:
        print("KS_SKIP: round3 already complete", flush=True)
        return
    old.p5.queue.preflight()
    import torch
    from fullscale import scale_shape as ss
    from fullscale.train import load_training_tensors
    start = time.perf_counter()
    if shutil.disk_usage(OUT).free < 512*2**20:
        raise RuntimeError("need 512 MiB free")
    print("KS_STAGE: T1 round2 verification", flush=True)
    done, original = read(prev.OUT/"round2_finished.json"), read(prev.OUT/"plan.json")
    design = metrics.design()
    if (not done["complete"] or done["protocol"] != R2_PROTOCOL or prev.digest(original) != R2_PROTOCOL
            or done["design_sha256"] != prev.digest(design) or original["design"] != design):
        raise ValueError("unexpected round2 design or protocol")
    audit(design, done)
    cells, _ = old.p5.manifest()
    if [c.key for c in cells] != original["training"]:
        raise ValueError("training grid changed")
    for seed in old.SEEDS_5:
        name = f"mf{seed}"
        if hashlib.sha256(prev.checkpoints()[name].read_bytes()).hexdigest() != original["hashes"][name]:
            raise ValueError(f"changed or missing MF {seed}")
    _, targets = load_training_tensors(cells,torch.device("cuda"))
    _, centers, radii = ss.normalize(targets)
    spec = regressions(cells,centers.cpu().numpy(),radii.cpu().numpy())
    previous_fit = read(prev.OUT/"calibration.json")
    np.testing.assert_allclose(spec["physical"]["coefficients"],previous_fit["physics"]["coefficients"],
                               rtol=1e-4,atol=1e-5)
    np.testing.assert_allclose(spec["plain"],previous_fit["log_ridge"],rtol=1e-4,atol=1e-5)
    spec["physical"], spec["plain"] = previous_fit["physics"], previous_fit["log_ridge"]
    manifest = read(prev.OUT/"simulations.json")
    plan = dict(version=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                prior=R2_PROTOCOL, references=prev.digest(manifest), regressions=spec,
                arms=ARMS, mf_seeds=old.SEEDS_5, paired_seeds=old.SEEDS_3, m=5000, draws=3,
                bridge_base=5000000, draw_base=6000000, dt=[G.DT,G.DT/2], bins=G.BINS)
    prev.freeze(OUT/"plan.json",plan)
    protocol = prev.digest(plan)
    models = {s:old.p5.model_for(cells,False,s) for s in old.SEEDS_5}
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        print(f"KS_STAGE: T2 crossed regression protocol={protocol}", flush=True)
        t2 = report_t2(run_stage(pool,design,models,spec,manifest,protocol,False))
        write(OUT/"t2_summary.json", t2)
        print("KS_SCORE: T2 external", json.dumps(t2["external"]["contrasts"]), flush=True)
        print("KS_STAGE: T3+T4 coupled references, shape limits and exact CPU OT", flush=True)
        result = paired_report(run_stage(pool,design,models,spec,manifest,protocol,True))
    write(OUT/"t34_summary.json",result)
    outcome = dict(complete=True, protocol=protocol, stages=["T1","T2","T3","T4"],
                   direction_consistent=result["all_positive"], session_hours=(time.perf_counter()-start)/3600)
    write(finished,outcome)
    print("KS_DECISION: round3",json.dumps(outcome),flush=True)


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use python scripts/launch_research.py --round3")
    main()
