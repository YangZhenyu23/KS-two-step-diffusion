"""Matched diffusivity and interaction controls for the frozen 45/36 design."""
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
from scripts import cloud_round4 as r4

t, G, E = r4.t, r4.G, r4.E
read, write, digest = t.read, t.write, t.prev.digest
OUT = t.old.p5.OUT / "round5_v1"
STEPS = 45 * 32_000
SEEDS = (88, 89, 90)
STAGES = {
    "moments": ("log10", "no_cross", "linear_cross", "quadratic_cross", "full"),
    "information": ("sigma_mask", "log10"),
    "encoding": ("log10", "factor_separate", "factor_cross"),
}
CONTRASTS = {
    "moments": [(k, "full") for k in ("no_cross", "linear_cross", "quadratic_cross", "log10")],
    "information": [("sigma_mask", "log10")],
    "encoding": [("factor_separate", "factor_cross"), ("log10", "factor_cross"),
                 ("log10", "factor_separate")],
}
R4_FILES = {"plan.json", "pair_check.json", "detail.csv", "sign.csv", "references.csv", "summary.json"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quarter_scores(path):
    """Recompute the replicate check from the locked 16-step particle draws."""
    expected = {(p["key"], p["region"], rep, seed, draw) for p in t.metrics.design() if p["sigma"] > 150
                for rep in (0, 1) for seed in SEEDS for draw in range(3)}
    rows = []
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["dt"], row["metric"]) != ("quarter", "particle"):
                continue
            key = row["key"], row["region"], int(row["rep"]), int(row["seed"]), int(row["draw"])
            if key not in expected:
                raise ValueError("unexpected or repeated round4 draw")
            expected.remove(key)
            rows.append(dict(region=key[1], rep=key[2], seed=key[3],
                             direct=float(row["direct"]), calibrated=float(row["calibrated"])))
    if expected:
        raise ValueError("missing round4 draws")
    return t.paired(rows)


def audit_round4():
    done = read(r4.OUT / "round4_finished.json")
    logged = read(G.RESULTS / "round4_v1/quarter_particle_pooled.json")
    if (not done["complete"] or done["protocol"] != logged["protocol"]
            or digest(read(r4.OUT / "plan.json")) != done["protocol"]
            or set(done["files"]) != R4_FILES
            or any(sha(r4.OUT / name) != h for name, h in done["files"].items())):
        raise ValueError("round4 incomplete or changed")
    report = read(r4.OUT / "summary.json")
    paired = report["paired"]["quarter_particle"]
    if digest(paired["pooled"]) != digest(logged["pooled"]) or len(paired["reps"]) != 2:
        raise ValueError("round4 pooled values or replicate count changed")
    if digest(quarter_scores(r4.OUT / "detail.csv")) != digest(paired):
        raise ValueError("round4 detail disagrees with summary")
    checks = [dict(shear=x["sigma_extrap"]["gain"], joint=x["corner"]["gain"], D=x["D"])
              for x in [paired["pooled"], *paired["reps"]]]
    decreasing = {zone: {metric: values["fq_"+metric] < values["cf_"+metric]
                         for metric in ("coupled_rms", "center")}
                  for zone, values in report["reference"].items()}
    return dict(protocol=done["protocol"], pooled_then_reps=checks, decreasing=decreasing,
                positive=all(x["shear"] > 0 and x["D"] > 0 for x in checks))


def ridge_controls(cells, centers, radii):
    """Refit each nested model on training moments only, keeping the free-radius offset."""
    from fullscale import scale_shape as ss
    full = ss.fit(cells, centers, radii)
    features, prior = zip(*(ss.features(c.sigma, c.mu) for c in cells))
    x = np.asarray(features)
    y = np.column_stack((centers, np.log(np.asarray(radii)/prior)))
    fits = {"full": full}
    for name, extra in (("no_cross", []), ("linear_cross", [4]), ("quadratic_cross", [5])):
        cols = [0, 1, 2, 3] + extra
        z = x[:, cols]
        penalty = 1e-3*np.diag([0]+[1]*(len(cols)-1))
        coeff = np.zeros((6, 4))
        coeff[cols] = np.linalg.solve(z.T@z+penalty, z.T@y)
        fits[name] = dict(full, coefficients=coeff.tolist())
    return fits


def predict(stage, models, fits, src, p):
    import torch
    from fullscale import scale_shape as ss
    from fullscale.model import sample_two_param
    source = torch.from_numpy(src)
    args = p["sigma"], p["mu"]
    clouds = {arm:sample_two_param(model, source, *args).numpy() for arm, model in models.items()}
    if stage == "moments":
        unit = ss.normalize(torch.from_numpy(clouds["log10"])[None])[0][0]
        clouds.update({arm:ss.restore(unit, spec, *args).numpy() for arm, spec in fits.items()})
    if set(clouds) != set(STAGES[stage]):
        raise ValueError("wrong arms")
    return clouds


def check_case(rows, stage, p, rep):
    pairs = {(seed, arm) for seed in SEEDS for arm in STAGES[stage]}
    for row in rows:
        pair = row["seed"], row["model"]
        if (pair not in pairs or row["rep"] != rep
                or any(row[k] != p[k] for k in ("key", "sigma", "mu", "region"))
                or not all(math.isfinite(row[k]) and row[k] >= 0
                           for k in ("center_sq", "radius_sq", "w2"))):
            raise ValueError("bad round5 score")
        pairs.remove(pair)
    if pairs:
        raise ValueError("incomplete case")


def compare(rows, baseline, candidate, zone):
    selected = [r for r in rows if zone == "all" or zone == r["region"]
                or (zone == "external" and r["region"] != "interpolation")]
    def scores(arm, field):
        return np.array([[t.average([r for r in selected if r["seed"] == s and r["rep"] == j
                                     and r["model"] == arm], field) for j in (0, 1)] for s in SEEDS])
    b, a = (scores(arm, "w2") for arm in (baseline, candidate))
    diff = b-a
    paired = diff.mean(1)
    spread = float(2*paired.std(ddof=1)/math.sqrt(len(paired)))
    return dict(baseline=float(b.mean()), candidate=float(a.mean()), gain=float(1-a.mean()/b.mean()),
                paired_2se=spread, seed_deltas=paired.tolist(), rep_deltas=diff.mean(0).tolist(),
                consistent=bool(paired.mean() > spread and min(paired) > 0 and min(diff.mean(0)) > 0),
                rmse={arm:{k:math.sqrt(scores(arm, k+"_sq").mean()) for k in ("center", "radius")}
                      for arm in (baseline, candidate)})


def score_stage(stage, design, models, fits, manifest, protocol, pool):
    folder = OUT / stage
    rows = []
    times = []
    items = [(p, j) for p in design for j in (0, 1)]
    for i, (p, rep) in enumerate(items, 1):
        file = folder / f"{p['key']}_{rep}.json"
        if not file.exists():
            start = time.perf_counter()
            src, ref = t.cloud(p, rep, manifest)
            clouds = {s:predict(stage, models[s], fits, src, p) for s in SEEDS}
            edges = t.common_edges([ref], clouds)
            meta = {k:p[k] for k in ("key", "region", "sigma", "mu")}
            jobs = [pool.submit(t.score_t2, dict(meta, seed=s, rep=rep), ref, clouds[s], edges)
                    for s in SEEDS]
            group = [row for job in jobs for row in job.result()]
            check_case(group, stage, p, rep)
            write(file, dict(protocol=protocol, rows=group, sha256=digest(group)))
            times.append(time.perf_counter()-start)
        record = read(file)
        group = record["rows"]
        if record["protocol"] != protocol or digest(group) != record["sha256"]:
            raise ValueError(f"stale or corrupt results: {file}")
        check_case(group, stage, p, rep)
        rows.extend(group)
        if i == 1 or i % 6 == 0 or i == len(items):
            eta = f"{np.mean(times)*(len(items)-i)/60:.1f} min" if times else "cached"
            print(f"KS_PROGRESS: {stage} {i}/{len(items)}, scoring ETA={eta}", flush=True)
    E.write_csv(folder / "detail.csv", rows)
    result = {f"{a}_vs_{b}": {z:compare(rows, b, a, z) for z in (*t.old.ZONES_4, "external", "all")}
              for b, a in CONTRASTS[stage]}
    write(folder / "summary.json", result)
    zone = "all" if stage == "information" else "external"
    for name, stats in result.items():
        print(f"KS_SCORE: {stage} {name} {zone} {json.dumps(stats[zone])}", flush=True)
    return result


def train_arm(cells, arm, seed, protocol):
    from fullscale.train import train_two_param, load_two
    folder = OUT / "models" / arm / str(seed)
    path, log, marker = (folder / k for k in ("mf_two_param.pt", "training_log.json", "verified.json"))
    if not marker.exists():
        print(f"KS_TRAIN: {arm} seed={seed}; timing updates 201-600", flush=True)
        train_two_param(cells, G.Config(device="cuda"), folder, steps=STEPS, batch_size=4096,
                        seed=seed, conditioning=arm, cuda_graph=True, max_ms_per_step=1.)
    stamp = dict(protocol=protocol, model=sha(path), log=sha(log))
    if marker.exists() and read(marker) != stamp:
        raise ValueError(f"changed checkpoint or training log: {folder}")
    model, info = load_two(path, "cuda")
    history = read(log)
    probe = next(r["probe_ms_per_step"] for r in history["rows"] if r["step"] == 600)
    if (info["seed"] != seed or info["step"] != STEPS or info["cells"] != [c.key for c in cells]
            or model.conditioning != arm or history["conditioning"] != arm or not history["cuda_graph"]
            or history["batch_size"] != 4096 or history["cell_sampling"] != "mixed"
            or history["lr"] != 1e-3 or not 0 < probe <= 1 or not math.isfinite(history["rows"][-1]["loss"])):
        raise ValueError(f"training protocol mismatch: {folder}")
    t.prev.freeze(marker, stamp)
    return model, dict(arm=arm, seed=seed, sha256=stamp["model"], seconds=history["seconds"],
                       probe_ms=probe, parameters=sum(x.numel() for x in model.parameters()))


def main():
    import fcntl
    if not os.path.samestat(os.fstat(9), (G.RESULTS / ".research-wave.lock").stat()):
        raise RuntimeError("expected GPU queue lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start = time.perf_counter()
    done = OUT / "round5_finished.json"
    if done.exists() and read(done)["complete"]:
        print("KS_SKIP: round5 already complete", flush=True)
        return
    t.old.p5.queue.preflight()
    import torch
    from fullscale import scale_shape as ss
    from fullscale.train import load_training_tensors
    plan, prev, manifest, _ = r4.inputs()
    audit = audit_round4()
    print("KS_AUDIT: round4", json.dumps(audit), flush=True)
    cells, _ = t.old.p5.manifest()
    if [c.key for c in cells] != prev["training"] or len(cells) != 45:
        raise ValueError("wrong training set")
    direct = {}
    for s in SEEDS:
        name = f"mf{s}"
        if sha(t.prev.checkpoints()[name]) != prev["hashes"][name]:
            raise ValueError(f"changed baseline: {name}")
        direct[s] = t.old.p5.model_for(cells, False, s)
    for p in prev["design"]:
        for rep in (0, 1):
            t.cloud(p, rep, manifest)
    _, targets = load_training_tensors(cells, torch.device("cuda"))
    _, centers, radii = ss.normalize(targets)
    fits = ridge_controls(cells, centers.cpu().numpy(), radii.cpu().numpy())
    np.testing.assert_allclose(fits["full"]["coefficients"], plan["regressions"]["physical"]["coefficients"],
                               rtol=1e-4, atol=1e-5)
    OUT.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(OUT).free < 512*2**20:
        raise RuntimeError("need 512 MiB free")
    spec = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                previous=r4.R3, round4=audit["protocol"], training=prev["training"], design=prev["design"],
                seeds=SEEDS, steps=STEPS, batch=4096, bins=G.BINS, arms=STAGES, fits=fits,
                contrasts=CONTRASTS, weights={str(s):prev["hashes"][f"mf{s}"] for s in SEEDS})
    t.prev.freeze(OUT / "plan.json", spec)
    protocol = digest(spec)
    write(OUT / "round4_audit.json", audit)
    print(f"KS_STAGE: round5 verified 45 training cells, 72 references; protocol={protocol}", flush=True)
    history, results = [], {}
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn")) as pool:
        for stage, names in STAGES.items():
            models = {s:{"log10":direct[s]} for s in SEEDS}
            for arm in names:
                if stage == "moments" or arm == "log10":
                    continue
                for seed in SEEDS:
                    models[seed][arm], entry = train_arm(cells, arm, seed, protocol)
                    history.append(entry)
                    write(OUT / "training.json", history)
                    eta = np.mean([a["seconds"] for a in history]) * (9-len(history))/60
                    print(f"KS_PROGRESS: trained {len(history)}/9, remaining training ~{eta:.1f} min "
                          "(excluding scoring)", flush=True)
            tag = digest(dict(protocol=protocol, stage=stage, checkpoints=history))
            results[stage] = score_stage(stage, prev["design"], models, fits, manifest, tag, pool)
    passed = {stage:all(results[stage][name]["external"]["consistent"] for name in names)
              for stage, names in (("moments", ["full_vs_no_cross"]),
                                   ("encoding", ["factor_cross_vs_factor_separate", "factor_cross_vs_log10"]))}
    passed["information"] = results["information"]["log10_vs_sigma_mask"]["all"]["consistent"]
    files = ["plan.json", "training.json", "round4_audit.json"]
    files.extend(f"{stage}/{name}" for stage in STAGES for name in ("summary.json", "detail.csv"))
    write(done, dict(complete=True, protocol=protocol, session_hours=(time.perf_counter()-start)/3600,
                     supported=passed, files={name:sha(OUT / name) for name in files}))
    print("KS_DECISION: round5", json.dumps(passed), flush=True)


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use python scripts/launch_research.py --round5")
    main()
