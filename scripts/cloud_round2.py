"""Run the pinned round-two evaluation on Bitahub. No neural training."""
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
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fullscale import evaluate as E, grid as G
from scripts import cloud_overnight as old, decompose_transport as transport
from scripts import round2_metrics as metrics

OUT = old.p5.OUT / "round2_v1"
PREV = old.OUT / "s3_simulations"
read = old.p5.queue.read
write = old.write_json


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def freeze(path, data):
    if path.exists():
        if digest(read(path)) != digest(data):
            raise ValueError(f"changed inputs, refusing to mix results: {path}")
    else:
        write(path, data)


def checkpoints():
    paths = {"shape88": old.p5.OUT / "shape/seed88/mf_two_param.pt"}
    for seed in old.SEEDS_5:
        paths[f"mf{seed}"] = old.p5.OUT / f"direct/seed{seed}/mf_two_param.pt"
        if seed in old.SEEDS_3:
            paths[f"dp{seed}"] = old.follow.OUT / f"moments_dp{seed}/direct_corrector.pt"
            paths[f"unit{seed}"] = old.OUT / f"s6_unit_dp/seed{seed}/unit_corrector.pt"
    return paths


def load_models(cells, hashes):
    import torch
    from fullscale import scale_shape as ss
    from fullscale.train import load_training_tensors
    from scripts.dp_two_param import TwoParamCorrector

    paths = checkpoints()
    spec = old.confirm._spec(cells, 88)
    _, targets = load_training_tensors(cells, torch.device("cuda"))
    _, center, radius = ss.normalize(targets)
    centers, radii = center.cpu().numpy(), radius.cpu().numpy()
    refit = ss.fit(cells, centers, radii)
    np.testing.assert_allclose(refit["coefficients"], spec["coefficients"], rtol=1e-4, atol=1e-5)
    plain = metrics.fit_plain(cells, centers, radii)
    freeze(OUT / "calibration.json", {"physics": spec, "log_ridge": plain.tolist()})
    models = {}
    for seed in old.SEEDS_5:
        mf = old.p5.model_for(cells, False, seed)
        dps = {}
        if seed in old.SEEDS_3:
            for kind in ("dp", "unit"):
                saved = torch.load(paths[f"{kind}{seed}"], map_location="cpu", weights_only=True)
                if (saved["seed"] != seed or saved["total_steps"] != 90000
                        or saved["mf_sha256"] != hashes[f"mf{seed}"]
                        or (kind == "unit" and saved["space"] != "unit_rms_v1")):
                    raise ValueError(f"wrong DP pairing: {kind}/{seed}")
                dp = TwoParamCorrector().cuda().eval()
                dp.load_state_dict(saved["model"])
                dps[kind] = dp
        models[seed] = (mf, dps)
    return models, spec, plain


def ablate(one, spec, plain, sigma, mu):
    import torch
    from fullscale import scale_shape as ss

    u, c, r = ss.normalize(one[None])
    if not torch.allclose(u[0]*r[0]+c[0], one, rtol=1e-5, atol=2e-6):
        raise ValueError("identity control failed")
    center, radius = ss.predict(spec, sigma, mu)
    b = metrics.basis(sigma, mu) @ plain
    return {"center_only": (one-c[0]+one.new_tensor(center)).numpy(),
            "radius_only": (u[0]*radius+c[0]).numpy(),
            "log_ridge": (u[0]*math.exp(b[3])+one.new_tensor(b[:3])).numpy(),
            "calibrated": ss.restore(u[0], spec, sigma, mu).numpy()}


def predict(model, source, spec, plain, sigma, mu):
    import torch
    from fullscale.model import sample_two_param
    from fullscale import scale_shape as ss
    from scripts.dp_two_param import apply_corrector

    mf, dps = model
    one = sample_two_param(mf, source, sigma, mu)
    two = sample_two_param(mf, source, sigma, mu, steps=2)
    preds = {"direct": one.numpy(), "direct_two": two.numpy(),
             "calibrated_two": ss.restore(ss.normalize(two[None])[0][0], spec, sigma, mu).numpy(),
             **ablate(one, spec, plain, sigma, mu)}
    if dps:
        raw = apply_corrector(dps["dp"], one, sigma, mu)
        preds["direct_dp"] = raw
        unit = ss.normalize(torch.from_numpy(raw)[None])[0][0]
        preds["dp_then_calibrated"] = ss.restore(unit, spec, sigma, mu).numpy()
        preds["unit_dp"], preds["unit_dp_renorm"] = old.apply_unit_corrector(
            dps["unit"], one, spec, sigma, mu)
    return preds


def latency(model, source, spec, sigma, mu, repeats=30):
    """CPU input -> GPU networks -> CPU output, with exactly the deployed postprocessing."""
    import torch
    from fullscale.model import sample_two_param
    from fullscale import scale_shape as ss
    from scripts.dp_two_param import apply_corrector

    mf, dps = model
    def run(arm):
        y = sample_two_param(mf, source, sigma, mu, steps=2 if arm.endswith("_two") else 1)
        if arm in ("direct", "direct_two"):
            return y
        if arm == "unit_dp_renorm":
            z = ss.normalize(y[None])[0][0]
            y = torch.from_numpy(apply_corrector(dps["unit"], z, sigma, mu))
        if arm in ("direct_dp", "dp_then_calibrated"):
            y = torch.from_numpy(apply_corrector(dps["dp"], y, sigma, mu))
            if arm == "direct_dp":
                return y
        return ss.restore(ss.normalize(y[None])[0][0], spec, sigma, mu)

    result = {}
    for arm in (*old.MF_ARMS, "direct_dp", "dp_then_calibrated", "unit_dp_renorm"):
        for _ in range(3):
            run(arm)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            run(arm)
            torch.cuda.synchronize()
            samples.append(1000*(time.perf_counter()-start))
        result[arm] = dict(median_ms=float(np.median(samples)), p90_ms=float(np.quantile(samples, .9)),
                           extra_mib=(torch.cuda.max_memory_allocated()-base)/2**20)
    return result


def particle_scores(ref, preds, rng_seed, m=5000, draws=3):
    """Use identical index pairs across all arms and both time steps."""
    rng = np.random.default_rng(rng_seed)
    weights = np.full(m, 1./m)
    values = {arm: [] for arm in metrics.EXACT}
    for _ in range(draws):
        i, j = [rng.choice(len(ref), m, replace=False) for _ in range(2)]
        ref_measure = (ref[i].astype(np.float64), weights)
        for arm in values:
            score = E.solve(ref_measure, (preds[arm][j].astype(np.float64), weights))
            values[arm].append(score["w2"])
    return values


def score(meta, refs, preds, edges, sample_seed):
    rows = []
    measures = {arm: E.measure(x, edges, G.BINS) for arm, x in preds.items()}
    for rep, ref in refs.items():
        target = E.measure(ref, edges, G.BINS)
        exact = particle_scores(ref, preds, sample_seed) if sample_seed is not None else {}
        for arm, measure in measures.items():
            result = transport.decompose(target, measure)
            result["unit_shape_w2"] = math.sqrt(result["shape_sq"]/(result["pred_rms"]*result["ref_rms"]))
            if arm in exact:
                result.update(particle_w2=float(np.mean(exact[arm])), draws=exact[arm])
            rows.append(dict(meta, model=arm, rep=rep, **result))
    return rows


def audit_grid(cells, regions):
    rows = []
    for seed in old.SEEDS_5:
        folder = old.OUT / f"s1_five_seed_mf/seed{seed}"
        old.follow.checked(folder, seed, cells, regions, old.MF_ARMS)
        with (folder / "detail.csv").open(encoding="utf-8", newline="") as stream:
            for raw in csv.DictReader(stream):
                r = {k: float(raw[k]) for k in ("w2", "center_sq", "scale_sq", "shape_sq")}
                r["unit_shape_w2"] = math.sqrt(r["shape_sq"]/(float(raw["ref_rms"])*float(raw["pred_rms"])))
                rows.append(dict(r, seed=seed, key=raw["key"], model=raw["model"], region=raw["region"]))
    report("r1_original155", rows)


def report(name, rows):
    stats = metrics.summarize(rows)
    comparisons = metrics.overview(stats)
    tails = {z: metrics.compare(stats, "direct", "calibrated", z, "worst10")
             for z in stats["direct"]}
    write(OUT / f"{name}.json", dict(by_seed=stats, comparisons=comparisons, worst10_vs_direct=tails))
    print(f"KS_SCORE: {name} rows={len(rows)} external_gain="
          f"{comparisons['calibrated_vs_direct']['external']['gain']:.4%}", flush=True)
    return comparisons


def previous_clouds(row, manifest, rep):
    from fullscale.generate import array_sha256, unit_ball

    refs = {}
    expected = unit_ball(G.N_PARTICLES, row["init_seeds"][rep or 0]).astype(np.float32)
    for label in (("coarse", "fine") if rep is None else (rep,)):
        key = row["key"]
        if rep is None:
            path = PREV / "halfstep" / f"{key}_{label}.npz"
            sha = manifest["halfstep"][key][label+"_sha256"]
        else:
            key = f"{key}_rep{rep}"
            path = PREV / "blind" / f"{key}.npz"
            sha = manifest["blind"][key]["reference_sha256"]
        initial, ref = old._load_npz(path)
        if not np.array_equal(initial, expected) or array_sha256(ref) != sha:
            raise ValueError(f"unmatched reference or source: {path}")
        refs[label] = ref
    return expected, refs


def simulate_new(design):
    from fullscale.generate import simulate, unit_ball, array_sha256

    path = OUT / "simulations.json"
    manifest = read(path) if path.exists() else {}
    index = 0
    for row in design:
        for rep in (0, 1):
            key = f"{row['key']}_rep{rep}"
            dest = OUT / "clouds" / f"{key}.npz"
            index += 1
            initial = unit_ball(G.N_PARTICLES, row["initial"][rep])
            if key in manifest:
                saved, ref = old._load_npz(dest)
                if (not np.array_equal(saved, initial.astype(np.float32))
                        or array_sha256(ref) != manifest[key]["reference_sha256"]):
                    raise ValueError(f"corrupt simulation: {key}")
                continue
            start = time.perf_counter()
            ref = simulate(initial, SimpleNamespace(**row), G.Config(device="cuda"), row["noise"][rep])
            elapsed = time.perf_counter()-start
            sha = old._save_cloud(dest, initial, ref, dict(row, rep=rep))
            manifest[key] = dict(reference_sha256=sha, seconds=elapsed)
            write(path, manifest)
            print(f"KS_CLOUD: {index}/72 {key} {elapsed:.2f}s", flush=True)
    if len(manifest) != 72:
        raise ValueError("unexpected number of new simulations")


def evaluate(pool, name, items, get_clouds, bundle, protocol, coupled=False):
    """Bound memory to one cell. Each seed shares edges with every other seed and arm."""
    import torch
    models, spec, plain = bundle
    seeds = old.SEEDS_3 if coupled else old.SEEDS_5
    rows = []
    started = time.perf_counter()
    fresh = 0
    for i, (row, rep) in enumerate(items):
        path = OUT / name / f"{row['key']}_{rep}.json"
        meta = {k: row[k] for k in ("key", "region", "sigma", "mu")}
        if not path.exists():
            source, refs = get_clouds(row, rep)
            clouds = {s: predict(models[s], torch.from_numpy(source), spec, plain,
                                 row["sigma"], row["mu"]) for s in seeds}
            # Extrema are sufficient to reproduce shared_edges without concatenating all predictions.
            bounds = [np.stack((x.min(0), x.max(0))) for x in
                      [*refs.values(), *(x for preds in clouds.values() for x in preds.values())]]
            edges = E.shared_edges(bounds, G.BINS)
            jobs = [pool.submit(score, dict(meta, seed=s), refs, clouds[s], edges,
                                4000000+100*i+s if coupled else None) for s in seeds]
            results = [r for job in jobs for r in job.result()]
            write(path, {"protocol": protocol, "rows": results, "sha256": digest(results)})
            fresh += 1
        saved = read(path)
        data = saved["rows"]
        expected = {(s, label, a) for s in seeds for label in (("coarse", "fine") if coupled else (rep,))
                    for a in (metrics.MF+metrics.DP if s in old.SEEDS_3 else metrics.MF)}
        if (saved["protocol"] != protocol or digest(data) != saved["sha256"] or len(data) != len(expected)
                or {(r["seed"], r["rep"], r["model"]) for r in data} != expected
                or any(r[k] != v for r in data for k, v in meta.items())):
            raise ValueError(f"mismatched result: {path}")
        rows.extend(data)
        if i < 2 or (i+1) % 5 == 0 or i+1 == len(items):
            elapsed = time.perf_counter()-started
            print(f"KS_PROGRESS: {name} {i+1}/{len(items)} new={fresh} seconds={elapsed:.1f}", flush=True)
    E.write_csv(OUT / name / "detail.csv", rows)
    return rows


def paired_reports(name, rows):
    for rep in (0, 1):
        report(f"{name}_rep{rep}", [r for r in rows if r["rep"] == rep])
    return report(name, rows)


def coupled_reports(rows):
    checks = {}
    for label in ("coarse", "fine"):
        part = [r for r in rows if r["rep"] == label]
        checks[label] = report(f"r3_{label}", part)
        # The particle sample is a different measure: do not reuse histogram decompositions.
        exact = {}
        for arm in metrics.EXACT:
            exact[arm] = {}
            for zone in (*old.ZONES_4, "all", "external"):
                subset = [r for r in part if r["model"] == arm and (zone in (r["region"], "all")
                          or (zone == "external" and r["region"] != "interpolation"))]
                exact[arm][zone] = {}
                for seed in old.SEEDS_3:
                    vals = [r["particle_w2"] for r in subset if r["seed"] == seed]
                    exact[arm][zone][str(seed)] = {"w2": float(np.mean(vals)), "n_cells": len(vals)}
        checks[label+"_particle"] = metrics.overview(exact)
        write(OUT / f"r3_{label}_particle.json", dict(by_seed=exact, comparisons=checks[label+"_particle"]))
    return checks


def main():
    import fcntl
    lock = G.RESULTS / ".research-wave.lock"
    if not os.path.samestat(os.fstat(9), lock.stat()):
        raise RuntimeError("expected Bitahub queue lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    OUT.mkdir(parents=True, exist_ok=True)
    finished = OUT / "round2_finished.json"
    if finished.exists() and read(finished).get("complete"):
        print("KS_SKIP: round2 already complete", flush=True)
        return
    old.p5.queue.preflight()
    import torch
    from fullscale.train import load_cell

    start = time.perf_counter()
    if shutil.disk_usage(OUT).free < 512*2**20:
        raise RuntimeError("need at least 512 MiB free for round2")
    cells, regions = old.p5.manifest()
    previous = read(old.OUT / "overnight_finished.json")
    manifest = read(PREV / "manifest.json")
    if (not previous["complete"] or previous["design_sha256"] != old.manifest_digest()
            or manifest["design_sha256"] != old.manifest_digest()):
        raise ValueError("incomplete or changed overnight inputs")
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in checkpoints().items()}
    design = metrics.design()
    plan = dict(design=design, training=[c.key for c in cells], hashes=hashes, previous=digest(manifest),
                version=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                primary="G_sigma - G_corner; direct vs calibrated; both reps positive, mean seed D > 2SE,"
                        " pooled relative and absolute contrasts positive", bins=G.BINS,
                seeds=old.SEEDS_5, dp_seeds=old.SEEDS_3, exact_arms=metrics.EXACT, m=5000, draws=3)
    freeze(OUT / "plan.json", plan)
    protocol = digest(plan)
    print(f"KS_STAGE: R1 audit, design={digest(design)} protocol={protocol}", flush=True)
    audit_grid(cells, regions)
    bundle = load_models(cells, hashes)
    blind = old.blind_design()
    reps = [(r, rep) for r in blind for rep in (0, 1)]
    for r, rep in reps:
        previous_clouds(r, manifest, rep)
    coupled = [(r, None) for r in blind if r["representative"]]
    for r, rep in coupled:
        previous_clouds(r, manifest, rep)

    def old_clouds(row, rep):
        return previous_clouds(row, manifest, rep)

    def grid_clouds(row, rep):
        clouds = load_cell(row["cell"])["clouds"]
        return clouds["source"], {rep: clouds["reference"]}

    def new_clouds(row, rep):
        source, ref = old._load_npz(OUT / "clouds" / f"{row['key']}_rep{rep}.npz")
        return source, {rep: ref}

    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        print("KS_STAGE: R2 ablations, both independent replicas and held-out grid", flush=True)
        blind_rows = evaluate(pool, "blind24", reps, old_clouds, bundle, protocol)
        paired_reports("r2_blind24", blind_rows)
        held = [(dict(c.meta(), region=regions[c.key], cell=c), 0)
                for c in G.full_grid() if regions[c.key] != "train"]
        report("r2_grid155", evaluate(pool, "grid155", held, grid_clouds, bundle, protocol))
        print("KS_STAGE: R3 paired dt, exact particle OT and end-to-end latency", flush=True)
        source, _ = old_clouds(blind[0], 0)
        timings = {str(s): latency(bundle[0][s], torch.from_numpy(source), bundle[1], 100., 10.)
                   for s in old.SEEDS_3}
        write(OUT / "r3_latency.json", dict(n=G.N_PARTICLES, sigma=100., mu=10., repeats=30, seeds=timings))
        checks = coupled_reports(evaluate(pool, "coupled8", coupled, old_clouds, bundle, protocol, True))
        print("KS_STAGE: R4 independent factorial design 36 x 2", flush=True)
        simulate_new(design)
        new = evaluate(pool, "factorial36", [(r, rep) for r in design for rep in (0, 1)],
                       new_clouds, bundle, protocol)

    print("KS_STAGE: R5 frozen contrast and sensitivity checks", flush=True)
    contrast = metrics.regional_test(new)
    comparisons = paired_reports("r4_factorial36", new)
    sensitivity = {pair: {zone: {key: result[pair][zone]["gain"] for key, result in checks.items()}
                          for zone in (*old.ZONES_4, "external")}
                   for pair in ("calibrated_vs_direct", "calibrated_vs_log_ridge",
                                "calibrated_two_vs_direct_two", "dp_then_calibrated_vs_calibrated_two",
                                "unit_dp_renorm_vs_calibrated_two")}
    write(OUT / "r5_sensitivity.json", sensitivity)
    outcome = dict(complete=True, protocol=protocol, design_sha256=digest(design), regional=contrast,
                   external={k: v["external"] for k, v in comparisons.items()},
                   session_hours=round((time.perf_counter()-start)/3600, 4))
    write(finished, outcome)
    print("KS_DECISION: round2", json.dumps(outcome), flush=True)


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use python scripts/launch_research.py --round2")
    main()
