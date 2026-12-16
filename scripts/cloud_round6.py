"""Sixth wave: 16-step multi-fidelity moment refit, canonical projections and attractive-KS control."""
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
from scripts import cloud_round5 as r5

r4, t, G, E = r5.r4, r5.t, r5.G, r5.E
old = t.old
read, write, digest, sha = t.read, t.write, t.prev.digest, r5.sha
OUT = old.p5.OUT / "round6_v1"
SEEDS = r5.SEEDS
STEPS = r5.STEPS
TRAIN_BRIDGE_FINE = 8_000_000
TRAIN_BRIDGE_QUARTER = 8_100_000
CANONICAL_CASES = ("r2_31", "r2_35")
ATTRACTIVE_SIGMAS = (85.0, 135.0, 185.0, 215.0)
ATTRACTIVE_MUS = (1.15, 3.35, 8.3, 14.2)
MF_MULTI_ARMS = ("direct", "cal_b4", "cal_b16", "cal_b4_quad", "cal_b16_quad")
ATTR_ARMS = ("direct", "center_only", "radius_only", "calibrated", "calibrated_two", "log_ridge")
R5_FILES = {
    "plan.json", "training.json", "round4_audit.json",
    "moments/summary.json", "moments/detail.csv",
    "information/summary.json", "information/detail.csv",
    "encoding/summary.json", "encoding/detail.csv",
}


def audit_round5():
    r4_audit = r5.audit_round4()
    done = read(r5.OUT / "round5_finished.json")
    if (not done["complete"]
            or set(done["files"]) != R5_FILES
            or digest(read(r5.OUT / "plan.json")) != done["protocol"]
            or any(sha(r5.OUT / name) != h for name, h in done["files"].items())):
        raise ValueError("round5 incomplete or altered")
    return dict(round4=r4_audit["protocol"], round5=done["protocol"], supported=done["supported"])


def attractive_subset(design):
    selected = [p for p in design
                if p["sigma"] in ATTRACTIVE_SIGMAS and p["mu"] in ATTRACTIVE_MUS]
    by_zone = {z: sum(p["region"] == z for p in selected) for z in old.ZONES_4}
    if len(selected) != 16 or any(n != 4 for n in by_zone.values()):
        raise ValueError(f"unbalanced attractive test subset: {by_zone}")
    return selected


def fit_moment_arms(cells, c4, r4_rad, c16, r16_rad):
    b4 = r5.ridge_controls(cells, c4, r4_rad)
    b16 = r5.ridge_controls(cells, c16, r16_rad)
    return {
        "cal_b4": b4["full"],
        "cal_b16": b16["full"],
        "cal_b4_quad": b4["quadratic_cross"],
        "cal_b16_quad": b16["quadratic_cross"],
    }


def training_16step_moments(cells, protocol, device="cuda"):
    """Simulate 16-step coupled training clouds and record 4- vs 16-step moments."""
    from fullscale.generate import array_sha256
    from fullscale.train import load_cell

    folder = OUT / "train16_moments"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    times = []
    shared_init = None
    for idx, cell in enumerate(cells):
        cache = folder / f"{cell.key}.json"
        if not cache.exists():
            t0 = time.perf_counter()
            payload = load_cell(cell)
            src = payload["clouds"]["initial"]
            ref4 = payload["clouds"]["reference"]
            meta = payload["meta"]
            expected_seed = 88 + 1009 * (cell.i * len(G.MU_GRID) + cell.j)
            if int(meta["noise_seed"]) != expected_seed:
                raise ValueError(f"unexpected noise seed at {cell.key}: {meta['noise_seed']}")
            if shared_init is None:
                shared_init = src
            elif not np.array_equal(shared_init, src):
                raise ValueError(f"initial cloud mismatch at {cell.key}")
            coarse_z, fine_z = t.split_noise(src.shape, expected_seed, TRAIN_BRIDGE_FINE + idx)
            if idx == 0:
                replay4 = old.simulate_with_noise(src, cell.sigma, cell.mu, coarse_z, device=device)
                np.testing.assert_allclose(replay4, ref4, rtol=1e-6, atol=1e-6)
            quarter_z = r4.quarter_noise(fine_z, TRAIN_BRIDGE_QUARTER + idx)
            ref16 = old.simulate_with_noise(src, cell.sigma, cell.mu, quarter_z,
                                            dt=G.DT / 4, device=device)
            c4, rad4 = t.moments(ref4)
            c16, rad16 = t.moments(ref16)
            rec = dict(
                key=cell.key, sigma=cell.sigma, mu=cell.mu,
                c4_x=float(c4[0]), c4_y=float(c4[1]), c4_z=float(c4[2]), r4=float(rad4),
                c16_x=float(c16[0]), c16_y=float(c16[1]), c16_z=float(c16[2]), r16=float(rad16),
                dx_16_minus_4=float(c16[0] - c4[0]),
                dr_16_minus_4=float(rad16 - rad4),
                ref4_sha256=array_sha256(ref4),
                ref16_sha256=array_sha256(ref16),
            )
            write(cache, dict(protocol=protocol, row=rec, sha256=digest(rec)))
            times.append(time.perf_counter() - t0)
        saved = read(cache)
        if saved["protocol"] != protocol or saved["sha256"] != digest(saved["row"]):
            raise ValueError(f"corrupt cached training moment: {cache}")
        rows.append(saved["row"])
        if idx == 0 or (idx + 1) % 5 == 0 or idx + 1 == len(cells):
            eta = f"{np.mean(times)*(len(cells)-idx-1)/60:.1f} min" if times else "cached"
            print(f"KS_PROGRESS: train16 {idx+1}/{len(cells)} ETA={eta}", flush=True)
    E.write_csv(OUT / "training_moments.csv", rows)
    c4 = np.array([[r["c4_x"], r["c4_y"], r["c4_z"]] for r in rows], dtype=np.float64)
    rad4 = np.array([r["r4"] for r in rows], dtype=np.float64)
    c16 = np.array([[r["c16_x"], r["c16_y"], r["c16_z"]] for r in rows], dtype=np.float64)
    rad16 = np.array([r["r16"] for r in rows], dtype=np.float64)
    return rows, fit_moment_arms(cells, c4, rad4, c16, rad16)


def fixed_shape_score(ref_sub, pred_sub, unit_shape, check_ot=False):
    """Exact Proposition 1 particle W2 reusing verified normalized shape distance."""
    c_ref, r_ref = t.moments(ref_sub)
    c_pred, r_pred = t.moments(pred_sub)
    h = float(unit_shape) ** 2
    center_sq = float((c_pred - c_ref) @ (c_pred - c_ref))
    radius_sq = float((r_ref - r_pred) ** 2)
    shape_sq = float(r_ref * r_pred * h)
    w2 = math.sqrt(max(0.0, center_sq + radius_sq + shape_sq))
    r_opt = r_ref * max(0.0, 1.0 - h / 2.0)
    opt_w2 = math.sqrt(max(0.0, r_ref ** 2 * (h - h ** 2 / 4.0)))
    if check_ot:
        weights = np.full(len(ref_sub), 1.0 / len(ref_sub))
        exact = E.solve((ref_sub.astype(np.float64), weights),
                        (pred_sub.astype(np.float64), weights))["w2"]
        if abs(exact - w2) > 2e-5:
            raise ValueError(f"fixed-shape identity drift: {exact} vs {w2}")
    return dict(
        w2=w2, optimal=opt_w2, ref_radius=r_ref, predicted_radius=r_pred,
        optimal_radius=r_opt, center_sq=center_sq, radius_sq=radius_sq,
        scale_opt_sq=float((r_pred - r_opt) ** 2), gap=float(w2 ** 2 - opt_w2 ** 2),
    )


def score_multifidelity_seed(meta, refs, preds, edges, past_shapes, draw_seed, m=5000):
    rng = np.random.default_rng(draw_seed)
    draws = [(rng.choice(len(refs[0]), m, replace=False),
              rng.choice(len(refs[0]), m, replace=False)) for _ in range(3)]
    measures = {arm: E.measure(x, edges, G.BINS) for arm, x in preds.items()}
    centers = {arm: t.moments(x)[0] for arm, x in preds.items()}
    rows = []
    for label, ref in zip(r4.LEVELS, refs):
        target = E.measure(ref, edges, G.BINS)
        c_ref = t.moments(ref)[0]
        hist_row = dict(meta, dt=label, metric="hist16", draw=-1)
        for arm in MF_MULTI_ARMS:
            hist_row[arm] = E.solve(target, measures[arm])["w2"]
            hist_row[f"{arm}_dx"] = float(centers[arm][0] - c_ref[0])
        rows.append(hist_row)
        for n, (a, b) in enumerate(draws):
            info = past_shapes[label, n]
            ref_sub = ref[a]
            _, r_check = t.moments(ref_sub)
            np.testing.assert_allclose(r_check, info["ref_radius"], rtol=1e-6, atol=2e-7)
            p_row = dict(meta, dt=label, metric="particle", draw=n,
                         optimal=info["optimal"], unit_shape=info["unit_shape"],
                         ref_radius=info["ref_radius"], optimal_radius=info["optimal_radius"])
            for arm in MF_MULTI_ARMS:
                verify = (arm == "cal_b16" and label == "quarter" and n == 0 and meta["seed"] == 88
                          and meta["rep"] == 0)
                sc = fixed_shape_score(ref_sub, preds[arm][b], info["unit_shape"], check_ot=verify)
                p_row[arm] = sc["w2"]
                if arm in ("cal_b4", "cal_b16", "cal_b16_quad"):
                    p_row[f"{arm}_center_sq"] = sc["center_sq"]
                    p_row[f"{arm}_scale_opt_sq"] = sc["scale_opt_sq"]
                    p_row[f"{arm}_gap"] = sc["gap"]
            np.testing.assert_allclose(
                [p_row["direct"], p_row["cal_b4"]],
                [info["direct"], info["calibrated"]],
                rtol=1e-5, atol=2e-5,
            )
            rows.append(p_row)
    return rows


def build_projection_record(p, coarse, quarter, raw88, dp_cloud, b4_cloud, b16_cloud, hashes):
    clouds = [quarter, raw88, dp_cloud, b4_cloud, b16_cloud]
    names = ["IPM (16 steps)", "MF", "MF + DP", "Calibrated (4-step fit)", "Calibrated (16-step fit)"]
    grid16 = E.shared_edges(clouds + [coarse], G.BINS)
    target16 = E.measure(quarter, grid16, G.BINS)
    scores = []
    for idx, x in enumerate(clouds):
        c, r = t.moments(x)
        w2 = 0.0 if idx == 0 else E.solve(target16, E.measure(x, grid16, G.BINS))["w2"]
        scores.append(dict(name=names[idx], cx=float(c[0]), radius=float(r), w2_vs_16step=float(w2)))
    c4, r4_val = t.moments(coarse)
    w2_4_vs_16 = E.solve(target16, E.measure(coarse, grid16, G.BINS))["w2"]
    lo = np.min([x.min(0) for x in clouds + [coarse]], axis=0).astype(float)
    hi = np.max([x.max(0) for x in clouds + [coarse]], axis=0).astype(float)
    edges = [np.arange(np.floor(l / 0.05) * 0.05 - 0.05,
                       np.ceil(h / 0.05) * 0.05 + 0.075, 0.05) for l, h in zip(lo, hi)]
    counts = []
    for x in clouds:
        planes = []
        for ax_a, ax_b in [(0, 1), (0, 2), (1, 2)]:
            hist = np.histogram2d(x[:, ax_a], x[:, ax_b], bins=(edges[ax_a], edges[ax_b]))[0]
            assert int(hist.sum()) == len(x)
            planes.append(hist.astype(int).tolist())
        counts.append(planes)
    coarse_axial = np.histogram(coarse[:, 0], bins=edges[0])[0].astype(int).tolist()
    return dict(
        key=p["key"], region=p["region"], sigma=p["sigma"], mu=p["mu"], seed=88,
        n=len(quarter), sha256=hashes, rows=names, scores=scores,
        coarse_reference=dict(cx=float(c4[0]), radius=float(r4_val),
                              w2_vs_16step=float(w2_4_vs_16), axial_counts=coarse_axial),
        edges=[e.round(6).tolist() for e in edges], counts=counts,
    )


def summarize_multifidelity(rows):
    out = {"contrasts": {}, "oracle_16step": {}, "axial_dx": {}}
    pairs = [
        ("cal_b4", "direct"),
        ("cal_b16", "direct"),
        ("cal_b16", "cal_b4"),
        ("cal_b16_quad", "direct"),
        ("cal_b16_quad", "cal_b16"),
    ]
    for dt in r4.LEVELS:
        for metric in ("particle", "hist16"):
            sub = [r for r in rows if r["dt"] == dt and r["metric"] == metric]
            tag = f"{dt}_{metric}"
            out["contrasts"][tag] = {}
            for cand, base in pairs:
                out["contrasts"][tag][f"{cand}_vs_{base}"] = dict(
                    pooled=t.contrast(sub, baseline=base, candidate=cand),
                    seeds={str(s): t.contrast([r for r in sub if r["seed"] == s],
                                              baseline=base, candidate=cand) for s in SEEDS},
                    reps=[t.contrast([r for r in sub if r["rep"] == j],
                                     baseline=base, candidate=cand) for j in (0, 1)],
                )
                # Paired 2SE on corner and sigma_extrap improvements across seeds
                for zone in ("sigma_extrap", "corner"):
                    z_rows = [r for r in sub if r["region"] == zone]
                    deltas = np.array([
                        t.average([r for r in z_rows if r["seed"] == s], base)
                        - t.average([r for r in z_rows if r["seed"] == s], cand)
                        for s in SEEDS
                    ])
                    spread = float(2 * deltas.std(ddof=1) / math.sqrt(len(SEEDS)))
                    rep_d = [
                        t.average([r for r in z_rows if r["rep"] == j], base)
                        - t.average([r for r in z_rows if r["rep"] == j], cand)
                        for j in (0, 1)
                    ]
                    out["contrasts"][tag][f"{cand}_vs_{base}"][f"{zone}_paired"] = dict(
                        mean_delta=float(deltas.mean()), paired_2se=spread,
                        seed_deltas=deltas.tolist(), rep_deltas=rep_d,
                        consistent=bool(deltas.mean() > spread and deltas.min() > 0 and min(rep_d) > 0),
                    )
        hsub = [r for r in rows if r["dt"] == dt and r["metric"] == "hist16"]
        out["axial_dx"][dt] = {
            zone: {arm: t.average([r for r in hsub if r["region"] == zone], f"{arm}_dx")
                   for arm in MF_MULTI_ARMS}
            for zone in r4.ZONES
        }
    q_part = [r for r in rows if r["dt"] == "quarter" and r["metric"] == "particle"]
    for zone in r4.ZONES:
        z = [r for r in q_part if r["region"] == zone]
        out["oracle_16step"][zone] = {
            "direct": t.average(z, "direct"),
            "optimal": t.average(z, "optimal"),
        }
        for arm in ("cal_b4", "cal_b16", "cal_b16_quad"):
            w2 = t.average(z, arm)
            gap = t.average(z, f"{arm}_gap")
            csq = t.average(z, f"{arm}_center_sq")
            ssq = t.average(z, f"{arm}_scale_opt_sq")
            tot = float(np.mean([r[arm] ** 2 for r in z]))
            out["oracle_16step"][zone][arm] = dict(
                w2=w2, gap=gap, center_sq=csq, scale_opt_sq=ssq,
                centroid_share_of_gap=csq / gap if gap > 0 else 0.0,
                centroid_share_of_total=csq / tot if tot > 0 else 0.0,
                recovered_fraction=((out["oracle_16step"][zone]["direct"] - w2)
                                    / (out["oracle_16step"][zone]["direct"]
                                       - out["oracle_16step"][zone]["optimal"])),
            )
    c16_vs_b4_joint = out["contrasts"]["quarter_particle"]["cal_b16_vs_cal_b4"]["corner_paired"]
    c16_vs_dir_joint = out["contrasts"]["quarter_particle"]["cal_b16_vs_direct"]["pooled"]["corner"]
    out["decision"] = dict(
        b16_improves_over_b4_in_joint_16step=c16_vs_b4_joint["consistent"],
        b16_restores_positive_joint_16step_gain=bool(c16_vs_dir_joint["gain"] > 0),
    )
    return out


def run_multifidelity(items, manifest, fits, models, dp88, hashes, protocol, pool, device="cuda"):
    from fullscale import scale_shape as ss
    from fullscale.generate import array_sha256
    from fullscale.model import sample_two_param
    from scripts.dp_two_param import apply_corrector
    import torch

    with (r4.OUT / "detail.csv").open(encoding="utf8", newline="") as f:
        r4_rows = [r for r in csv.DictReader(f) if r["metric"] == "particle"]
    past_all = {
        (r["key"], int(r["rep"]), int(r["seed"]), r["dt"], int(r["draw"])): {
            k: float(r[k]) for k in ("direct", "calibrated", "optimal", "unit_shape",
                                     "ref_radius", "optimal_radius")
        }
        for r in r4_rows
    }
    with (r4.OUT / "references.csv").open(encoding="utf8", newline="") as f:
        expected_q_sha = {(r["key"], int(r["rep"])): r["quarter_sha256"] for r in csv.DictReader(f)}

    case_dir = OUT / "multifidelity/cases"
    proj_dir = OUT / "projections"
    case_dir.mkdir(parents=True, exist_ok=True)
    proj_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    durations = []
    for i, (p, rep) in enumerate(items):
        cfile = case_dir / f"{p['key']}_{rep}.json"
        pfile = proj_dir / f"{p['key']}.json"
        need_proj = (p["key"] in CANONICAL_CASES and rep == 0 and not pfile.exists())
        if not cfile.exists() or need_proj:
            t0 = time.perf_counter()
            src, coarse, fine = r4.saved_inputs(i, p, rep, manifest)
            _, halves = t.split_noise(src.shape, p["noise"][rep], 5_000_000 + i)
            quarters = r4.quarter_noise(halves, r4.BRIDGE + i)
            quarter = old.simulate_with_noise(src, p["sigma"], p["mu"], quarters,
                                              dt=G.DT / 4, device=device)
            q_sha = array_sha256(quarter)
            if q_sha != expected_q_sha[p["key"], rep]:
                raise ValueError(f"16-step replay SHA mismatch at {p['key']} rep={rep}")
            refs = (coarse, fine, quarter)
            preds = {}
            raw88_tensor = None
            for seed, model in models.items():
                one = sample_two_param(model, torch.from_numpy(src), p["sigma"], p["mu"])
                if seed == 88:
                    raw88_tensor = one
                u = ss.normalize(one[None])[0][0]
                preds[seed] = {
                    "direct": one.numpy(),
                    **{arm: ss.restore(u, spec, p["sigma"], p["mu"]).numpy()
                       for arm, spec in fits.items()},
                }
            if p["key"] in CANONICAL_CASES and rep == 0:
                dp_cloud = apply_corrector(dp88, raw88_tensor, p["sigma"], p["mu"])
                proj_hashes = dict(mf88=hashes["mf88"], dp88=hashes["dp88"],
                                   coarse_ref=array_sha256(coarse), quarter_ref=q_sha)
                proj = build_projection_record(
                    p, coarse, quarter, preds[88]["direct"], dp_cloud,
                    preds[88]["cal_b4"], preds[88]["cal_b16"], proj_hashes,
                )
                write(pfile, proj)
            if not cfile.exists():
                edges = t.common_edges(refs, preds)
                meta_base = dict(key=p["key"], sigma=p["sigma"], mu=p["mu"],
                                 region=p["region"], rep=rep)
                jobs = []
                for seed in SEEDS:
                    past = {(lv, n): past_all[p["key"], rep, seed, lv, n]
                            for lv in r4.LEVELS for n in range(3)}
                    jobs.append(pool.submit(
                        score_multifidelity_seed, dict(meta_base, seed=seed),
                        refs, preds[seed], edges, past, 6_000_000 + 100 * i + seed,
                    ))
                group = [row for job in jobs for row in job.result()]
                write(cfile, dict(protocol=protocol, rows=group, sha256=digest(group)))
            durations.append(time.perf_counter() - t0)
        rec = read(cfile)
        if rec["protocol"] != protocol or rec["sha256"] != digest(rec["rows"]):
            raise ValueError(f"stale multifidelity case: {cfile}")
        all_rows.extend(rec["rows"])
        if i == 0 or (i + 1) % 6 == 0 or i + 1 == len(items):
            eta = f"{np.mean(durations)*(len(items)-i-1)/60:.1f} min" if durations else "cached"
            print(f"KS_PROGRESS: multifidelity {i+1}/{len(items)} ETA={eta}", flush=True)

    projections = {k: read(proj_dir / f"{k}.json") for k in CANONICAL_CASES}
    write(OUT / "canonical_projections.json", projections)
    E.write_csv(OUT / "multifidelity/detail.csv", all_rows)
    summary = summarize_multifidelity(all_rows)
    write(OUT / "multifidelity/summary.json", summary)
    print("KS_SCORE: multifidelity", json.dumps(summary["decision"]), flush=True)
    return summary


def generate_attractive_data(cells, test_design, protocol, device="cuda"):
    """Generate 45 attractive-KS training clouds and 32 balanced 4-region test clouds."""
    from fullscale.generate import array_sha256, unit_ball
    from fullscale.train import load_cell

    train_dir = OUT / "attractive_data/clouds"
    test_dir = OUT / "attractive_test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    for idx, cell in enumerate(cells):
        path = train_dir / f"{cell.key}.npz"
        info = path.with_suffix(".json")
        if not (path.is_file() and info.is_file() and read(info).get("protocol") == protocol):
            base = load_cell(cell)
            src = base["clouds"]["initial"]
            seed = int(base["meta"]["noise_seed"])
            rng = np.random.RandomState(seed)
            noises = [rng.normal(size=src.shape) for _ in range(round(G.FINAL_TIME / G.DT))]
            ref = old.simulate_with_noise(src, cell.sigma, cell.mu, noises,
                                          chi=-G.CHI, dt=G.DT, device=device)
            meta = dict(schema="ks_attractive_v1", key=cell.key, sigma=cell.sigma,
                        mu=cell.mu, chi=-G.CHI, dt=G.DT, noise_seed=seed)
            sha_ref = old._save_cloud(path, src, ref, meta)
            write(info, dict(protocol=protocol, reference_sha256=sha_ref))
        if idx == 0 or (idx + 1) % 15 == 0:
            print(f"KS_PROGRESS: attractive_train_sim {idx+1}/{len(cells)}", flush=True)

    test_items = [(p, rep) for p in test_design for rep in (0, 1)]
    for idx, (p, rep) in enumerate(test_items):
        path = test_dir / f"{p['key']}_rep{rep}.npz"
        info = path.with_suffix(".json")
        if not (path.is_file() and info.is_file() and read(info).get("protocol") == protocol):
            src = unit_ball(G.N_PARTICLES, p["initial"][rep]).astype(np.float32)
            rng = np.random.RandomState(p["noise"][rep])
            noises = [rng.normal(size=src.shape) for _ in range(round(G.FINAL_TIME / G.DT))]
            ref = old.simulate_with_noise(src, p["sigma"], p["mu"], noises,
                                          chi=-G.CHI, dt=G.DT, device=device)
            meta = dict(schema="ks_attractive_test_v1", key=p["key"], rep=rep,
                        sigma=p["sigma"], mu=p["mu"], region=p["region"], chi=-G.CHI)
            sha_ref = old._save_cloud(path, src, ref, meta)
            write(info, dict(protocol=protocol, reference_sha256=sha_ref,
                             source_sha256=array_sha256(src)))
        if idx == 0 or (idx + 1) % 8 == 0 or idx + 1 == len(test_items):
            print(f"KS_PROGRESS: attractive_test_sim {idx+1}/{len(test_items)}", flush=True)


def run_attractive_benchmark(cells, test_design, protocol, pool, device="cuda"):
    import torch
    from fullscale import scale_shape as ss
    from fullscale.train import load_training_tensors, load_two, train_two_param

    generate_attractive_data(cells, test_design, protocol, device=device)
    data_root = OUT / "attractive_data"
    models, history = {}, []
    for seed in SEEDS:
        m_dir = OUT / f"attractive/models/{seed}"
        pt, log_p, mark = (m_dir / k for k in ("mf_two_param.pt", "training_log.json", "verified.json"))
        if not mark.exists():
            print(f"KS_TRAIN: attractive_ks seed={seed}", flush=True)
            train_two_param(cells, G.Config(device=device, chi=-G.CHI), m_dir,
                            steps=STEPS, batch_size=4096, seed=seed, conditioning="log10",
                            cuda_graph=(device == "cuda"),
                            max_ms_per_step=(1.0 if device == "cuda" else None),
                            data_dir=data_root)
        stamp = dict(protocol=protocol, model=sha(pt), log=sha(log_p))
        if mark.exists() and read(mark) != stamp:
            raise ValueError(f"altered attractive checkpoint: {m_dir}")
        net, info = load_two(pt, device)
        if info["seed"] != seed or info["step"] != STEPS:
            raise ValueError(f"attractive checkpoint metadata mismatch: {m_dir}")
        t.prev.freeze(mark, stamp)
        log_doc = read(log_p)
        models[seed] = (net.eval(), {})
        history.append(dict(seed=seed, sha256=stamp["model"], seconds=log_doc["seconds"]))
    write(OUT / "attractive/training.json", history)

    _, targets = load_training_tensors(cells, torch.device(device), data_dir=data_root)
    _, centers, radii = ss.normalize(targets)
    c_np, r_np = centers.cpu().numpy(), radii.cpu().numpy()
    phys_spec = ss.fit(cells, c_np, r_np)
    plain_spec = t.metrics.fit_plain(cells, c_np, r_np)

    rows = []
    case_dir = OUT / "attractive/cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    for p in test_design:
        for rep in (0, 1):
            cfile = case_dir / f"{p['key']}_{rep}.json"
            if not cfile.exists():
                src, ref = old._load_npz(OUT / f"attractive_test/{p['key']}_rep{rep}.npz")
                src_t = torch.from_numpy(src).to(device)
                preds = {}
                for seed in SEEDS:
                    arm_clouds = t.prev.predict(models[seed], src_t, phys_spec, plain_spec,
                                                p["sigma"], p["mu"])
                    preds[seed] = {k: arm_clouds[k] for k in ATTR_ARMS}
                edges = t.common_edges([ref], preds)
                meta = dict(key=p["key"], sigma=p["sigma"], mu=p["mu"],
                            region=p["region"], rep=rep)
                jobs = [pool.submit(t.score_t2, dict(meta, seed=s), ref, preds[s], edges)
                        for s in SEEDS]
                group = [row for job in jobs for row in job.result()]
                write(cfile, dict(protocol=protocol, rows=group, sha256=digest(group)))
            rec = read(cfile)
            if rec["protocol"] != protocol or rec["sha256"] != digest(rec["rows"]):
                raise ValueError(f"stale attractive score: {cfile}")
            rows.extend(rec["rows"])

    E.write_csv(OUT / "attractive/detail.csv", rows)
    contrasts = {
        f"{cand}_vs_{base}": {
            zone: r5.compare(rows, base, cand, zone)
            for zone in (*old.ZONES_4, "external", "all")
        }
        for base, cand in [("direct", "calibrated"), ("direct", "calibrated_two"),
                           ("log_ridge", "calibrated"), ("direct", "center_only"),
                           ("direct", "radius_only")]
    }
    pair_rows = []
    by_case = {}
    for row in rows:
        if row["model"] in ("direct", "calibrated"):
            key = (row["key"], row["rep"], row["seed"])
            meta = {k: row[k] for k in ("key", "sigma", "mu", "region", "rep", "seed")}
            by_case.setdefault(key, meta)[row["model"]] = row["w2"]
    pair_rows = list(by_case.values())
    regional = t.paired(pair_rows)
    summary = dict(
        physical_coefficients=phys_spec["coefficients"],
        contrasts=contrasts,
        regional=regional,
        decision=dict(
            exterior_calibrated_consistent=contrasts["calibrated_vs_direct"]["external"]["consistent"],
            beats_log_ridge_consistent=contrasts["calibrated_vs_log_ridge"]["external"]["consistent"],
            regional_contrast_positive=bool(
                regional["pooled"]["D"] > 0
                and all(x["D"] > 0 for x in regional["reps"])
                and regional["mean"] > regional["paired_2se"]
            ),
        ),
    )
    write(OUT / "attractive/summary.json", summary)
    print("KS_SCORE: attractive", json.dumps(summary["decision"]), flush=True)
    return summary


def main():
    import fcntl
    from scripts.dp_two_param import TwoParamCorrector
    import torch

    if not os.path.samestat(os.fstat(9), (G.RESULTS / ".research-wave.lock").stat()):
        raise RuntimeError("expected GPU queue lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    done = OUT / "round6_finished.json"
    if done.is_file() and read(done)["complete"]:
        print("KS_SKIP: round6 already complete", flush=True)
        return
    old.p5.queue.preflight()
    if shutil.disk_usage(OUT).free < 2048 * 2 ** 20:
        raise RuntimeError("need 2 GiB free for round6 clouds and models")

    prior = audit_round5()
    plan, prev, manifest, items = r4.inputs()
    cells, _ = old.p5.manifest()
    if [c.key for c in cells] != prev["training"] or len(cells) != 45:
        raise ValueError("training cell list changed")
    models = {}
    for seed in SEEDS:
        key = f"mf{seed}"
        if sha(t.prev.checkpoints()[key]) != prev["hashes"][key]:
            raise ValueError(f"changed MF checkpoint: {key}")
        models[seed] = old.p5.model_for(cells, False, seed).eval()
    dp_path = t.prev.checkpoints()["dp88"]
    if sha(dp_path) != prev["hashes"]["dp88"]:
        raise ValueError("changed dp88 checkpoint")
    dp_saved = torch.load(dp_path, map_location="cpu", weights_only=True)
    dp88 = TwoParamCorrector().eval()
    dp88.load_state_dict(dp_saved["model"])

    for i, (p, rep) in enumerate(items):
        r4.saved_inputs(i, p, rep, manifest)
    attr_design = attractive_subset(prev["design"])

    spec = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        prior=prior,
        training=prev["training"],
        high_shear_cases=[(p["key"], rep) for p, rep in items],
        canonical_cases=CANONICAL_CASES,
        attractive_design=[p["key"] for p in attr_design],
        train_bridge=[TRAIN_BRIDGE_FINE, TRAIN_BRIDGE_QUARTER],
        seeds=SEEDS,
        steps=STEPS,
    )
    t.prev.freeze(OUT / "plan.json", spec)
    protocol = digest(spec)
    print(f"KS_STAGE: round6 verified prior rounds; protocol={protocol}", flush=True)

    _, fits = training_16step_moments(cells, protocol, device="cuda")
    np.testing.assert_allclose(fits["cal_b4"]["coefficients"],
                               plan["regressions"]["physical"]["coefficients"],
                               rtol=1e-4, atol=1e-5)

    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        mf_summary = run_multifidelity(items, manifest, fits, models, dp88,
                                       prev["hashes"], protocol, pool, device="cuda")
        attr_summary = run_attractive_benchmark(cells, attr_design, protocol, pool, device="cuda")

    tracked_files = [
        "plan.json",
        "training_moments.csv",
        "canonical_projections.json",
        "multifidelity/summary.json",
        "multifidelity/detail.csv",
        "attractive/training.json",
        "attractive/summary.json",
        "attractive/detail.csv",
    ]
    decision = dict(multifidelity=mf_summary["decision"], attractive=attr_summary["decision"])
    write(done, dict(
        complete=True,
        protocol=protocol,
        session_hours=(time.perf_counter() - started) / 3600,
        decision=decision,
        files={name: sha(OUT / name) for name in tracked_files},
    ))
    print("KS_DECISION: round6", json.dumps(decision), flush=True)


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use python scripts/launch_research.py --round6")
    main()
