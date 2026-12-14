"""Overnight Bitahub queue: P8 extra seeds, P5-F capacity, P7 blind/error/boundary, P6 full 3-seed physical & normalized-space DP.

All stages follow docs/RESEARCH_PLAN.md (§3–§5), save atomic resumable artifacts
under results/fullscale/sensitivity_experiment/p5_extrapolation_v1/overnight_v1/,
and never modify existing P1–P5 or confirm_v1 checkpoints.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fullscale.grid import (
    BINS, CHI, DATA, DELTA, DT, FINAL_TIME, MU_GRID, N_PARTICLES, R0, SIGMA_GRID,
    Config, full_grid,
)
from scripts import cloud_confirm as confirm
from scripts import cloud_followup as follow
from scripts import cloud_shape as p5

OUT = p5.OUT / "overnight_v1"
SEEDS_3 = (88, 89, 90)
SEEDS_5 = (88, 89, 90, 91, 92)
MF_ARMS = ("direct", "direct_two", "calibrated", "calibrated_two")
ZONES_4 = ("interpolation", "sigma_extrap", "mu_extrap", "corner")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def record(name: str, data: dict) -> None:
    write_json(OUT / f"{name}.json", data)
    print(f"KS_DECISION: overnight_{name} {json.dumps(data, allow_nan=False)}", flush=True)


# ---------------------------------------------------------------------------
# Frozen off-grid experimental designs (validated before any simulation)
# ---------------------------------------------------------------------------

def blind_design() -> list[dict]:
    """24 strictly off-grid blind points (6 per region), disjoint from 200-grid and confirm_v1."""
    spec = {
        "interpolation": [
            (25.0, 0.13), (55.0, 0.32), (85.0, 0.78),
            (115.0, 1.25), (135.0, 2.05), (145.0, 3.20),
        ],
        "sigma_extrap": [
            (155.0, 0.20), (165.0, 0.50), (175.0, 0.85),
            (185.0, 1.40), (192.0, 2.20), (197.0, 3.10),
        ],
        "mu_extrap": [
            (25.0, 4.60), (45.0, 5.60), (75.0, 7.10),
            (105.0, 8.80), (125.0, 9.50), (145.0, 11.20),
        ],
        "corner": [
            (155.0, 4.60), (165.0, 5.60), (175.0, 7.10),
            (185.0, 8.80), (192.0, 9.50), (197.0, 11.20),
        ],
    }
    confirm_pairs = {(row["sigma"], row["mu"]) for row in confirm.probes()}
    rows = []
    idx = 0
    for region in ZONES_4:
        for slot, (sigma, mu) in enumerate(spec[region]):
            if any(math.isclose(sigma, g, abs_tol=1e-9) for g in SIGMA_GRID):
                raise ValueError(f"blind sigma {sigma} lands on SIGMA_GRID")
            if any(math.isclose(mu, g, abs_tol=1e-9) for g in MU_GRID):
                raise ValueError(f"blind mu {mu} lands on MU_GRID")
            if (sigma, mu) in confirm_pairs:
                raise ValueError(f"blind point {(sigma, mu)} overlaps confirm_v1")
            if region in ("interpolation", "mu_extrap") and not (10.0 <= sigma <= 150.0):
                raise ValueError(f"bad sigma for {region}: {sigma}")
            if region in ("sigma_extrap", "corner") and not (sigma > 150.0):
                raise ValueError(f"bad sigma for {region}: {sigma}")
            if region in ("interpolation", "sigma_extrap") and not (0.1 <= mu <= confirm.TRAIN_MU_MAX):
                raise ValueError(f"bad mu for {region}: {mu}")
            if region in ("mu_extrap", "corner") and not (mu > confirm.TRAIN_MU_MAX):
                raise ValueError(f"bad mu for {region}: {mu}")
            rows.append({
                "key": f"b_{region[:3]}{slot}_s{sigma:g}_m{str(mu).replace('.', 'p')}",
                "sigma": float(sigma), "mu": float(mu), "region": region,
                "representative": slot in (1, 4),
                "init_seeds": [200001 + 2 * idx, 200002 + 2 * idx],
                "noise_seeds": [300001 + 1009 * (2 * idx), 300001 + 1009 * (2 * idx + 1)],
                "halfstep_seed": 400001 + 1009 * idx,
            })
            idx += 1
    if len(rows) != 24 or len({r["key"] for r in rows}) != 24:
        raise ValueError("expected 24 unique blind points")
    if sum(r["representative"] for r in rows) != 8:
        raise ValueError("expected 8 representative blind points (2 per region)")
    return rows


def boundary_design() -> list[dict]:
    """16 far-extrapolation points to map the calibration failure boundary."""
    rows = []
    for sigma in (30.0, 80.0, 130.0):
        for mu in (12.6, 15.8, 20.0):
            rows.append({"key": f"far_hi_s{sigma:g}_m{str(mu).replace('.', 'p')}",
                         "sigma": sigma, "mu": mu, "region": "far_mu_high"})
        rows.append({"key": f"far_lo_s{sigma:g}_m0p05",
                     "sigma": sigma, "mu": 0.05, "region": "far_mu_low"})
    for sigma in (250.0, 300.0):
        for mu in (1.0, 10.0):
            rows.append({"key": f"far_sh_s{sigma:g}_m{mu:g}",
                         "sigma": sigma, "mu": mu, "region": "far_sigma"})
    for idx, row in enumerate(rows):
        row["noise_seed"] = 500001 + 1009 * idx
    if len(rows) != 16 or len({r["key"] for r in rows}) != 16:
        raise ValueError("expected 16 unique boundary points")
    return rows


def transfer_design() -> list[dict]:
    """8 zero-shot initial-radius transfer points (R0 in {0.7, 1.3} x 4 regions)."""
    params = [
        ("interpolation", 80.0, 1.0),
        ("sigma_extrap", 180.0, 1.0),
        ("mu_extrap", 80.0, 10.0),
        ("corner", 180.0, 10.0),
    ]
    rows = []
    idx = 0
    for radius in (0.7, 1.3):
        for region, sigma, mu in params:
            rows.append({
                "key": f"tr_r{str(radius).replace('.', 'p')}_{region[:3]}_s{sigma:g}_m{mu:g}",
                "sigma": sigma, "mu": mu, "region": region, "r0": radius,
                "init_seed": 600001 + idx, "noise_seed": 610001 + 1009 * idx,
            })
            idx += 1
    if len(rows) != 8 or len({r["key"] for r in rows}) != 8:
        raise ValueError("expected 8 unique transfer points")
    return rows


def manifest_digest() -> str:
    payload = {"blind": blind_design(), "boundary": boundary_design(), "transfer": transfer_design()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Exact KS integrator with explicit noise (for strict coupled-noise half-step)
# ---------------------------------------------------------------------------

def simulate_with_noise(initial: np.ndarray, sigma: float, mu: float, noises: list[np.ndarray],
                        *, chi: float = CHI, delta: float = DELTA, dt: float = DT,
                        chunk: int = 256, device: str = "cuda") -> np.ndarray:
    """Identical equations to upstream simulate_original, accepting pre-drawn Gaussian increments."""
    import torch

    with torch.no_grad():
        points = torch.as_tensor(initial, device=device, dtype=torch.float64).clone()
        n = len(points)
        scale = math.sqrt(2.0 * float(mu) * float(dt))
        for raw_noise in noises:
            points[:, 0] += dt * float(sigma) * torch.exp(-points[:, 1].square() - points[:, 2].square())
            force = torch.empty_like(points)
            for start in range(0, n, chunk):
                disp = points[start:start + chunk, None, :] - points[None, :, :]
                sq = disp.square().sum(-1)
                rad = torch.where(sq > 0, sq.sqrt(), torch.ones_like(sq))
                fac = (delta**2 - sq) / (4.0 * math.pi * rad * (sq + delta**2).square())
                fac = torch.where(sq > 0, fac, torch.zeros_like(sq))
                force[start:start + chunk] = -(chi / n) * (disp * fac[..., None]).sum(1)
            step_noise = torch.as_tensor(raw_noise, dtype=points.dtype, device=device)
            points = points + dt * force + scale * step_noise
            if not torch.isfinite(points).all():
                raise FloatingPointError("Non-finite KS particles")
        return points.cpu().numpy().astype(np.float32)


def coupled_halfstep_pair(initial: np.ndarray, sigma: float, mu: float, seed: int,
                          *, device: str = "cuda", chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Run coarse (dt=0.005, 4 steps) and fine (dt=0.0025, 8 steps) with coupled Brownian paths."""
    rng = np.random.default_rng(seed)
    fine_noises = [rng.standard_normal(initial.shape) for _ in range(8)]
    coarse_noises = [(fine_noises[2 * k] + fine_noises[2 * k + 1]) / math.sqrt(2.0) for k in range(4)]
    coarse = simulate_with_noise(initial, sigma, mu, coarse_noises, dt=DT, chunk=chunk, device=device)
    fine = simulate_with_noise(initial, sigma, mu, fine_noises, dt=DT / 2.0, chunk=chunk, device=device)
    return coarse, fine


# ---------------------------------------------------------------------------
# Physics-aware zero-shot moment restoration for R0 != 1
# ---------------------------------------------------------------------------

def restore_with_r0(points, spec: dict, sigma: float, mu: float, r0: float):
    """Apply the trained dimensionless residual predictor with an updated initial radius R0."""
    from fullscale import scale_shape as ss

    prior = math.sqrt(0.6 * r0**2 + 6.0 * mu * FINAL_TIME)
    shear = sigma * FINAL_TIME / r0
    fraction = 6.0 * mu * FINAL_TIME / prior**2
    x = np.asarray([1.0, shear, shear**2, fraction, shear * fraction, shear**2 * fraction])
    out = x @ np.asarray(spec["coefficients"])
    center = out[:3] * (r0 / R0)
    radius = prior * math.exp(float(out[3]))
    return points * radius + points.new_tensor(center)


# ---------------------------------------------------------------------------
# Normalized-space DP corrector (docs/RESEARCH_PLAN.md §4 P6)
# ---------------------------------------------------------------------------

def train_unit_corrector(mf_model, cells, config: Config, *, updates_per_cell: int = 2000,
                         batch: int = 2000, alpha: float = 1.0, blocks: int = 2,
                         residual_weight: float = 1.0, ot_refresh: int = 10, lr: float = 1e-4,
                         seed: int = 88, probe_limit_ms: float = 250.0) -> dict:
    """Train a TwoParamCorrector purely on centered, unit-RMS clouds with exact CPU OT."""
    import torch
    from fullscale.model import sample_two_param
    from fullscale.scale_shape import normalize
    from fullscale.train import load_cell
    from scripts.dp_two_param import TwoParamCorrector, exact_assignment

    device = torch.device("cuda")
    print(f"KS_UNIT_DP: pre-computing normalized MF & reference clouds for {len(cells)} cells", flush=True)
    mf_units, tgt_units = [], []
    for cell in cells:
        payload = load_cell(cell)
        source = torch.from_numpy(payload["clouds"]["source"])
        with torch.no_grad():
            mf_raw = sample_two_param(mf_model, source, cell.sigma, cell.mu)
            u_mf, _, _ = normalize(mf_raw[None])
            u_tgt, _, _ = normalize(torch.from_numpy(payload["clouds"]["reference"])[None])
        mf_units.append(u_mf[0].to(device))
        tgt_units.append(u_tgt[0].to(device))

    log_sigma = torch.tensor([math.log10(c.sigma) for c in cells], dtype=torch.float32, device=device)
    log_mu = torch.tensor([math.log10(c.mu) for c in cells], dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TwoParamCorrector(width=64, alpha=alpha, blocks=blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total = updates_per_cell * len(cells)
    print(f"training unit_dp corrector: {len(cells)} cells x {updates_per_cell} = {total} steps, "
          f"batch {batch}, alpha {alpha}", flush=True)

    rows = []
    started = time.perf_counter()
    matched = None
    batch_idx = None
    env_fixed = 0
    probe_start = 0.0
    for step in range(1, total + 1):
        model.train()
        env = int(torch.randint(len(cells), (1,)).item())
        if batch_idx is None or (step - 1) % ot_refresh == 0:
            env_fixed = env
            batch_idx = torch.randperm(config.n_train, device=device)[:batch]
            x_mf = mf_units[env_fixed][batch_idx]
            x_tgt = tgt_units[env_fixed][batch_idx]
            cs = log_sigma[env_fixed].expand(batch, 1)
            cm = log_mu[env_fixed].expand(batch, 1)
            with torch.no_grad():
                current = model(x_mf, cs, cm).cpu().numpy()
            perm, _, _ = exact_assignment(current, x_tgt.cpu().numpy())
            matched = torch.as_tensor(perm, dtype=torch.long, device=device)
        else:
            x_mf = mf_units[env_fixed][batch_idx]
            x_tgt = tgt_units[env_fixed][batch_idx]
            cs = log_sigma[env_fixed].expand(batch, 1)
            cm = log_mu[env_fixed].expand(batch, 1)

        refined = model(x_mf, cs, cm)
        transport = (refined - x_tgt[matched]).square().sum(-1).mean()
        residual = (refined - x_mf).square().sum(-1).mean()
        loss = transport + residual_weight * residual
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite unit_dp loss at {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step in (ot_refresh, 4 * ot_refresh):
            torch.cuda.synchronize()
            if step == ot_refresh:
                probe_start = time.perf_counter()
            else:
                ms = 1000.0 * (time.perf_counter() - probe_start) / (3 * ot_refresh)
                print(f"DP probe (unit_dp): {ms:.3f} ms/update including exact OT, "
                      f"ETA {ms * (total - step) / 60000:.1f} min", flush=True)
                if ms > probe_limit_ms:
                    raise RuntimeError(f"unit_dp time exceeds {probe_limit_ms} ms/update")

        if step == 1 or step % max(total // 10, 1) == 0 or step == total:
            rows.append({"step": step, "loss": float(loss.item()),
                         "transport": float(transport.item()),
                         "residual": float(residual.item())})
            print(f"  step {step}/{total} loss={loss.item():.5g} "
                  f"transport={transport.item():.5g} residual={residual.item():.5g}", flush=True)

    seconds = time.perf_counter() - started
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return {"model": model, "seconds": seconds, "rows": rows, "total_steps": total}


def apply_unit_corrector(unit_dp, raw_cloud, spec: dict, sigma: float, mu: float):
    """Apply unit_dp in centered unit-RMS space and return both restored variants."""
    import torch
    from fullscale.scale_shape import normalize, restore
    from scripts.dp_two_param import apply_corrector

    u_in, _, _ = normalize(raw_cloud[None])
    u_out = torch.from_numpy(apply_corrector(unit_dp, u_in[0], sigma, mu))
    plain = restore(u_out, spec, sigma, mu).numpy()
    u_re, _, _ = normalize(u_out[None])
    renorm = restore(u_re[0], spec, sigma, mu).numpy()
    return plain, renorm


# ---------------------------------------------------------------------------
# Scoring helpers (spawn-safe CPU workers)
# ---------------------------------------------------------------------------

def _score_bundle(payload):
    from scripts import decompose_transport as transport

    meta, ref, preds = payload
    return [{**meta, **row} for row in transport.score_cell(ref, preds)]


def _score_multi_metric(payload):
    """Compute 12/16/24-bin histogram W2 and m=5000 particle-level exact OT (3 draws)."""
    import ot
    from scipy.spatial.distance import cdist
    from fullscale import evaluate as E

    meta, ref, preds, seed_base = payload
    out = []
    for bins in (12, 16, 24):
        edges = E.shared_edges([ref, *preds.values()], bins)
        ref_m = E.measure(ref, edges, bins)
        for name, cloud in preds.items():
            val = E.solve(ref_m, E.measure(cloud, edges, bins))["w2"]
            out.append({**meta, "model": name, "metric": f"hist_{bins}", "w2": val})
    m = 5000
    w = np.full(m, 1.0 / m, dtype=np.float64)
    rng = np.random.default_rng(seed_base)
    draws = [(rng.choice(len(ref), m, replace=False), rng.choice(len(ref), m, replace=False))
             for _ in range(3)]
    for name, cloud in preds.items():
        vals = []
        for idx_r, idx_p in draws:
            cost = cdist(ref[idx_r].astype(np.float64), cloud[idx_p].astype(np.float64), metric="sqeuclidean")
            val, info = ot.emd2(w, w, cost, log=True, numItermax=3_000_000)
            if int(info.get("result_code", -1)) != 1:
                raise RuntimeError(f"particle exact OT failed: {info.get('warning')}")
            vals.append(math.sqrt(max(float(val), 0.0)))
        out.append({**meta, "model": name, "metric": "particle_m5000", "w2": float(np.mean(vals)),
                    "w2_std": float(np.std(vals, ddof=1))})
    return out


def evaluate_list(items, predict_fn, folder: Path, metadata: dict):
    from fullscale import evaluate
    from scripts import decompose_transport as transport

    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / "summary.json"
    if summary_path.is_file() and p5.queue.read(summary_path).get("complete"):
        return p5.queue.read(summary_path)
    rows = []
    print(f"KS_SCORE: {folder.name}, {len(items)} cells, shared grid", flush=True)
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        for start in range(0, len(items), 8):
            chunk = items[start:start + 8]
            inputs = []
            for item in chunk:
                meta, ref, preds = predict_fn(item)
                inputs.append((meta, ref, preds))
            for scored in pool.map(_score_bundle, inputs):
                rows.extend(scored)
            print(f"KS_SCORE: {folder.name} {start + len(chunk)}/{len(items)} cells", flush=True)
    stats = transport.aggregate(rows)
    for name, groups in stats.items():
        for region, data in groups.items():
            group = [r for r in rows if r["model"] == name and region in ("all", r["region"])]
            data["radius_rmse"] = float(np.sqrt(data["mean"]["scale_sq"]))
            data["unit_shape_w2"] = float(np.mean([
                np.sqrt(r["shape_sq"] / (r["pred_rms"] * r["ref_rms"])) for r in group]))
            data["p90"] = float(np.quantile([r["w2"] for r in group], 0.9))
    evaluate.write_csv(folder / "detail.csv", rows)
    payload = {"complete": True, **metadata, "models": stats}
    write_json(summary_path, payload)
    return payload


def summarize_seeds(reports: list[dict], candidate: str, baseline: str, zones: tuple[str, ...]) -> dict:
    out = {}
    for zone in zones:
        a = [r["models"][candidate][zone]["mean"]["w2"] for r in reports]
        b = [r["models"][baseline][zone]["mean"]["w2"] for r in reports]
        comp = p5.queue.compare(a, b)
        comp["gain"] = 1.0 - sum(a) / sum(b)
        comp["wins"] = sum(x < y for x, y in zip(a, b))
        out[zone] = comp
    return out


# ---------------------------------------------------------------------------
# Stage S1: P8 Extra training seeds (91, 92) -> full 5-seed MF table
# ---------------------------------------------------------------------------

def mf_four_arms(mf, spec: dict, source_np: np.ndarray, sigma: float, mu: float) -> dict:
    import torch
    from fullscale.model import sample_two_param
    from fullscale.scale_shape import normalize, restore

    source = torch.from_numpy(np.asarray(source_np, dtype=np.float32))
    one = sample_two_param(mf, source, sigma, mu)
    two = sample_two_param(mf, source, sigma, mu, steps=2)
    u1, _, _ = normalize(one[None])
    u2, _, _ = normalize(two[None])
    return {
        "direct": one.numpy(),
        "direct_two": two.numpy(),
        "calibrated": restore(u1[0], spec, sigma, mu).numpy(),
        "calibrated_two": restore(u2[0], spec, sigma, mu).numpy(),
    }


def stage_s1_extra_seeds(cells, regions, spec: dict) -> list[dict]:
    from fullscale.train import load_cell

    print("KS_STAGE: S1 extra seeds 91, 92 (5-seed MF table)", flush=True)
    held = [c for c in full_grid() if regions[c.key] != "train"]
    reports = []
    for seed in SEEDS_5:
        mf = p5.model_for(cells, False, seed)
        folder = OUT / "s1_five_seed_mf" / f"seed{seed}"

        def predict(c, _mf=mf):
            clouds = load_cell(c)["clouds"]
            meta = {"key": c.key, "sigma": c.sigma, "mu": c.mu, "region": regions[c.key]}
            return meta, clouds["reference"], mf_four_arms(_mf, spec, clouds["source"], c.sigma, c.mu)

        reports.append(evaluate_list(held, predict, folder,
                                     {"seed": seed, "training": [c.key for c in cells], "width": 64}))
    record("s1_five_seed_mf", {
        "seeds": list(SEEDS_5),
        "calibrated_vs_direct": summarize_seeds(reports, "calibrated", "direct", (*ZONES_4, "all")),
        "calibrated_two_vs_calibrated": summarize_seeds(reports, "calibrated_two", "calibrated", (*ZONES_4, "all")),
        "calibrated_two_vs_direct": summarize_seeds(reports, "calibrated_two", "direct", (*ZONES_4, "all")),
    })
    return reports


# ---------------------------------------------------------------------------
# Stage S2: P5-F Capacity-matched control (width=112, seeds 88, 89, 90)
# ---------------------------------------------------------------------------

def width112_model_for(cells, seed: int):
    from fullscale.train import load_two, train_two_param

    folder = OUT / "s2_width112" / f"seed{seed}"
    ckpt = folder / "mf_two_param.pt"
    log = folder / "training_log.json"
    print(f"KS_ARM: P5-F width=112 direct, seed={seed}, reuse={ckpt.is_file()}", flush=True)
    if not ckpt.is_file():
        if log.exists():
            raise RuntimeError(f"missing width=112 checkpoint: {ckpt}")
        train_two_param(cells, Config(device="cuda"), folder, steps=p5.STEPS, batch_size=4096,
                        seed=seed, width=112, cuda_graph=True, max_ms_per_step=1.8, shape_target=False)
    model, meta = load_two(ckpt, "cuda")
    if meta["architecture"]["width"] != 112 or meta["seed"] != seed or meta["step"] != p5.STEPS:
        raise RuntimeError(f"unexpected width=112 checkpoint: {ckpt}")
    return model


def stage_s2_capacity(cells, regions, spec: dict) -> list[dict]:
    from fullscale.train import load_cell

    print("KS_STAGE: S2 P5-F capacity-matched width=112 (seeds 88, 89, 90)", flush=True)
    held = [c for c in full_grid() if regions[c.key] != "train"]
    reports = []
    for seed in SEEDS_3:
        mf = width112_model_for(cells, seed)
        folder = OUT / "s2_width112_eval" / f"seed{seed}"

        def predict(c, _mf=mf):
            clouds = load_cell(c)["clouds"]
            meta = {"key": c.key, "sigma": c.sigma, "mu": c.mu, "region": regions[c.key]}
            return meta, clouds["reference"], mf_four_arms(_mf, spec, clouds["source"], c.sigma, c.mu)

        n_params = sum(p.numel() for p in mf.parameters())
        reports.append(evaluate_list(held, predict, folder,
                                     {"seed": seed, "training": [c.key for c in cells],
                                      "width": 112, "n_params": int(n_params)}))
    record("s2_capacity_width112", {
        "seeds": list(SEEDS_3),
        "n_params_width112": reports[0]["n_params"],
        "calibrated_vs_direct_w112": summarize_seeds(reports, "calibrated", "direct", (*ZONES_4, "all")),
        "w112_direct_mu_w2": [r["models"]["direct"]["mu_extrap"]["mean"]["w2"] for r in reports],
        "w112_calibrated_mu_w2": [r["models"]["calibrated"]["mu_extrap"]["mean"]["w2"] for r in reports],
    })
    return reports


# ---------------------------------------------------------------------------
# Stage S3: P7 Independent physical simulations (48 blind + 8 half-step + 16 boundary + 8 transfer)
# ---------------------------------------------------------------------------

def _save_cloud(path: Path, initial: np.ndarray, reference: np.ndarray, meta: dict) -> str:
    from fullscale.generate import array_sha256

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, initial=initial.astype(np.float32),
                            reference=reference.astype(np.float32),
                            meta=np.asarray(json.dumps(meta)))
    tmp.replace(path)
    return array_sha256(reference)


def _cached_cloud(path: Path, expected_sha: str | None) -> bool:
    from fullscale.generate import array_sha256

    if not expected_sha or not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as payload:
            return array_sha256(payload["reference"]) == expected_sha
    except Exception:
        return False


def stage_s3_simulations() -> dict:
    from fullscale.generate import simulate, unit_ball

    print("KS_STAGE: S3 P7 independent simulations (80 GPU runs)", flush=True)
    sim_dir = OUT / "s3_simulations"
    sim_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = sim_dir / "manifest.json"
    saved = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {
        "design_sha256": manifest_digest(), "blind": {}, "halfstep": {}, "boundary": {}, "transfer": {},
        "sim_seconds_samples": [],
    }
    if saved.get("design_sha256") != manifest_digest():
        raise ValueError("overnight simulation design changed; refusing to mix manifests")

    cfg = Config(device="cuda")
    shared_initial = np.load(DATA / "initial.npy")

    # 3.1 Blind 24 points x 2 independent replicates (48 simulations)
    for row in blind_design():
        for rep in (0, 1):
            ckey = f"{row['key']}_rep{rep}"
            path = sim_dir / "blind" / f"{ckey}.npz"
            if _cached_cloud(path, saved["blind"].get(ckey, {}).get("reference_sha256")):
                print(f"KS_CLOUD: blind {ckey} cached", flush=True)
                continue
            t0 = time.perf_counter()
            init = unit_ball(N_PARTICLES, row["init_seeds"][rep])
            ref = simulate(init, type("P", (), row)(), cfg, row["noise_seeds"][rep])
            sec = time.perf_counter() - t0
            sha = _save_cloud(path, init, ref, {**row, "rep": rep, "seconds": round(sec, 3)})
            saved["blind"][ckey] = {"reference_sha256": sha, "seconds": round(sec, 3)}
            saved["sim_seconds_samples"].append(round(sec, 3))
            write_json(manifest_path, saved)
            print(f"KS_CLOUD: blind {ckey} {sec:.1f}s", flush=True)

    # 3.2 Coupled-noise half-step dt=0.005 vs dt=0.0025 on 8 representative blind points
    for row in [r for r in blind_design() if r["representative"]]:
        ckey = row["key"]
        path_c = sim_dir / "halfstep" / f"{ckey}_coarse.npz"
        path_f = sim_dir / "halfstep" / f"{ckey}_fine.npz"
        rec = saved["halfstep"].get(ckey, {})
        if (_cached_cloud(path_c, rec.get("coarse_sha256"))
                and _cached_cloud(path_f, rec.get("fine_sha256"))):
            print(f"KS_CLOUD: halfstep {ckey} cached", flush=True)
            continue
        t0 = time.perf_counter()
        init = unit_ball(N_PARTICLES, row["init_seeds"][0])
        coarse, fine = coupled_halfstep_pair(init, row["sigma"], row["mu"], row["halfstep_seed"])
        sec = time.perf_counter() - t0
        sha_c = _save_cloud(path_c, init, coarse, {**row, "dt": DT, "coupled": True})
        sha_f = _save_cloud(path_f, init, fine, {**row, "dt": DT / 2.0, "coupled": True})
        saved["halfstep"][ckey] = {"coarse_sha256": sha_c, "fine_sha256": sha_f, "seconds": round(sec, 3)}
        write_json(manifest_path, saved)
        print(f"KS_CLOUD: halfstep {ckey} {sec:.1f}s", flush=True)

    # 3.3 16 far-extrapolation failure boundary points (shared initial cloud)
    for row in boundary_design():
        ckey = row["key"]
        path = sim_dir / "boundary" / f"{ckey}.npz"
        if _cached_cloud(path, saved["boundary"].get(ckey, {}).get("reference_sha256")):
            print(f"KS_CLOUD: boundary {ckey} cached", flush=True)
            continue
        t0 = time.perf_counter()
        ref = simulate(shared_initial, type("P", (), row)(), cfg, row["noise_seed"])
        sec = time.perf_counter() - t0
        sha = _save_cloud(path, shared_initial, ref, {**row, "seconds": round(sec, 3)})
        saved["boundary"][ckey] = {"reference_sha256": sha, "seconds": round(sec, 3)}
        write_json(manifest_path, saved)
        print(f"KS_CLOUD: boundary {ckey} {sec:.1f}s", flush=True)

    # 3.4 8 zero-shot initial-radius transfer points (R0 in {0.7, 1.3})
    for row in transfer_design():
        ckey = row["key"]
        path = sim_dir / "transfer" / f"{ckey}.npz"
        if _cached_cloud(path, saved["transfer"].get(ckey, {}).get("reference_sha256")):
            print(f"KS_CLOUD: transfer {ckey} cached", flush=True)
            continue
        t0 = time.perf_counter()
        init = unit_ball(N_PARTICLES, row["init_seed"]) * float(row["r0"])
        ref = simulate(init, type("P", (), row)(), cfg, row["noise_seed"])
        sec = time.perf_counter() - t0
        sha = _save_cloud(path, init, ref, {**row, "seconds": round(sec, 3)})
        saved["transfer"][ckey] = {"reference_sha256": sha, "seconds": round(sec, 3)}
        write_json(manifest_path, saved)
        print(f"KS_CLOUD: transfer {ckey} {sec:.1f}s", flush=True)

    record("s3_simulations", {
        "design_sha256": saved["design_sha256"],
        "n_blind_clouds": len(saved["blind"]),
        "n_halfstep_pairs": len(saved["halfstep"]),
        "n_boundary_clouds": len(saved["boundary"]),
        "n_transfer_clouds": len(saved["transfer"]),
        "median_sim_seconds": float(np.median(saved["sim_seconds_samples"])) if saved["sim_seconds_samples"] else None,
    })
    return saved


# ---------------------------------------------------------------------------
# Stage S4: Blind eval (5 seeds + width=112), physical floor, half-step error,
#           boundary & transfer eval, 12/24-bin & particle OT, throughput/VRAM audit
# ---------------------------------------------------------------------------

def _load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return payload["initial"].copy(), payload["reference"].copy()


def stage_s4_p7_analysis(cells, spec: dict, sim_manifest: dict) -> None:
    import torch
    from fullscale import evaluate as E
    from fullscale.model import sample_two_param
    from fullscale.scale_shape import normalize, restore

    print("KS_STAGE: S4 blind/floor/half-step/boundary/transfer/multi-metric/cost", flush=True)
    sim_dir = OUT / "s3_simulations"
    blind_rows = blind_design()

    # 4.1 Physical reproducibility floor (rep0 vs rep1) & coupled half-step error (coarse vs fine)
    floor_path = OUT / "s4_physical_references.json"
    if not floor_path.is_file():
        floor_by_region = {z: [] for z in ZONES_4}
        floor_detail = {}
        for row in blind_rows:
            _, r0 = _load_npz(sim_dir / "blind" / f"{row['key']}_rep0.npz")
            _, r1 = _load_npz(sim_dir / "blind" / f"{row['key']}_rep1.npz")
            w2 = E.score_pair(r0, r1, BINS)["w2"]
            floor_by_region[row["region"]].append(w2)
            floor_detail[row["key"]] = {"region": row["region"], "sigma": row["sigma"], "mu": row["mu"], "floor_w2": w2}
        half_by_region = {z: [] for z in ZONES_4}
        half_detail = {}
        for row in [r for r in blind_rows if r["representative"]]:
            _, c_ref = _load_npz(sim_dir / "halfstep" / f"{row['key']}_coarse.npz")
            _, f_ref = _load_npz(sim_dir / "halfstep" / f"{row['key']}_fine.npz")
            w2 = E.score_pair(c_ref, f_ref, BINS)["w2"]
            half_by_region[row["region"]].append(w2)
            half_detail[row["key"]] = {"region": row["region"], "sigma": row["sigma"], "mu": row["mu"], "dt_error_w2": w2}
        write_json(floor_path, {
            "floor_region_mean": {z: float(np.mean(v)) for z, v in floor_by_region.items()},
            "floor_all_mean": float(np.mean([v["floor_w2"] for v in floor_detail.values()])),
            "halfstep_region_mean": {z: float(np.mean(v)) for z, v in half_by_region.items()},
            "halfstep_all_mean": float(np.mean([v["dt_error_w2"] for v in half_detail.values()])),
            "floor_detail": floor_detail,
            "halfstep_detail": half_detail,
        })
    phys_ref = p5.queue.read(floor_path)
    record("s4_physical_references", {
        "floor_region_mean": phys_ref["floor_region_mean"],
        "floor_all_mean": phys_ref["floor_all_mean"],
        "halfstep_region_mean": phys_ref["halfstep_region_mean"],
        "halfstep_all_mean": phys_ref["halfstep_all_mean"],
    })

    # 4.2 5-seed direct/calibrated MF on 24 blind points (rep0, fresh initial cloud)
    blind_reports = []
    for seed in SEEDS_5:
        mf = p5.model_for(cells, False, seed)
        folder = OUT / "s4_blind_mf" / f"seed{seed}"

        def predict_blind(row, _mf=mf):
            init, ref = _load_npz(sim_dir / "blind" / f"{row['key']}_rep0.npz")
            meta = {"key": row["key"], "sigma": row["sigma"], "mu": row["mu"], "region": row["region"]}
            return meta, ref, mf_four_arms(_mf, spec, init, row["sigma"], row["mu"])

        blind_reports.append(evaluate_list(blind_rows, predict_blind, folder, {"seed": seed, "set": "blind24"}))

    # 4.3 width=112 (3 seeds) on 24 blind points
    blind_w112 = []
    for seed in SEEDS_3:
        mf = width112_model_for(cells, seed)
        folder = OUT / "s4_blind_w112" / f"seed{seed}"

        def predict_w112(row, _mf=mf):
            init, ref = _load_npz(sim_dir / "blind" / f"{row['key']}_rep0.npz")
            meta = {"key": row["key"], "sigma": row["sigma"], "mu": row["mu"], "region": row["region"]}
            return meta, ref, mf_four_arms(_mf, spec, init, row["sigma"], row["mu"])

        blind_w112.append(evaluate_list(blind_rows, predict_w112, folder, {"seed": seed, "width": 112, "set": "blind24"}))

    record("s4_blind_mf", {
        "seeds": list(SEEDS_5),
        "calibrated_vs_direct": summarize_seeds(blind_reports, "calibrated", "direct", (*ZONES_4, "all")),
        "calibrated_two_vs_calibrated": summarize_seeds(blind_reports, "calibrated_two", "calibrated", (*ZONES_4, "all")),
        "width112_vs_width64_direct_mu": [
            r["models"]["direct"]["mu_extrap"]["mean"]["w2"] for r in blind_w112],
        "width112_calibrated_vs_direct": summarize_seeds(blind_w112, "calibrated", "direct", (*ZONES_4, "all")),
    })

    # 4.4 16 far-extrapolation failure boundary points (seeds 88, 89, 90)
    b_rows = boundary_design()
    boundary_reports = []
    for seed in SEEDS_3:
        mf = p5.model_for(cells, False, seed)
        folder = OUT / "s4_boundary" / f"seed{seed}"

        def predict_boundary(row, _mf=mf):
            init, ref = _load_npz(sim_dir / "boundary" / f"{row['key']}.npz")
            meta = {"key": row["key"], "sigma": row["sigma"], "mu": row["mu"], "region": row["region"]}
            return meta, ref, mf_four_arms(_mf, spec, init, row["sigma"], row["mu"])

        boundary_reports.append(evaluate_list(b_rows, predict_boundary, folder, {"seed": seed, "set": "boundary16"}))
    record("s4_boundary", {
        "calibrated_vs_direct": summarize_seeds(
            boundary_reports, "calibrated", "direct", ("far_mu_high", "far_mu_low", "far_sigma", "all")),
        "calibrated_two_vs_direct": summarize_seeds(
            boundary_reports, "calibrated_two", "direct", ("far_mu_high", "far_mu_low", "far_sigma", "all")),
    })

    # 4.5 8 zero-shot initial-radius transfer points (R0 = 0.7, 1.3)
    t_rows = transfer_design()
    transfer_reports = []
    for seed in SEEDS_3:
        mf = p5.model_for(cells, False, seed)
        folder = OUT / "s4_transfer" / f"seed{seed}"

        def predict_transfer(row, _mf=mf):
            init, ref = _load_npz(sim_dir / "transfer" / f"{row['key']}.npz")
            source = torch.from_numpy(init)
            one = sample_two_param(_mf, source, row["sigma"], row["mu"])
            u1, _, _ = normalize(one[None])
            preds = {
                "direct": one.numpy(),
                "calibrated_fixed_r0": restore(u1[0], spec, row["sigma"], row["mu"]).numpy(),
                "calibrated_scaled_r0": restore_with_r0(u1[0], spec, row["sigma"], row["mu"], row["r0"]).numpy(),
            }
            meta = {"key": row["key"], "sigma": row["sigma"], "mu": row["mu"],
                    "region": f"r0_{row['r0']}", "r0": row["r0"]}
            return meta, ref, preds

        transfer_reports.append(evaluate_list(t_rows, predict_transfer, folder, {"seed": seed, "set": "transfer8"}))
    record("s4_transfer", {
        "scaled_r0_vs_direct": summarize_seeds(transfer_reports, "calibrated_scaled_r0", "direct", ("r0_0.7", "r0_1.3", "all")),
        "fixed_r0_vs_direct": summarize_seeds(transfer_reports, "calibrated_fixed_r0", "direct", ("r0_0.7", "r0_1.3", "all")),
    })

    # 4.6 12/16/24-bin sensitivity + m=5000 particle-level exact OT on 8 representative blind points
    multi_path = OUT / "s4_multi_metric.json"
    if not multi_path.is_file():
        rep_rows = [r for r in blind_rows if r["representative"]]
        all_rows = []
        with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
            for seed in SEEDS_3:
                mf = p5.model_for(cells, False, seed)
                jobs = []
                for idx, row in enumerate(rep_rows):
                    init, ref = _load_npz(sim_dir / "blind" / f"{row['key']}_rep0.npz")
                    preds = mf_four_arms(mf, spec, init, row["sigma"], row["mu"])
                    meta = {"seed": seed, "key": row["key"], "region": row["region"],
                            "sigma": row["sigma"], "mu": row["mu"]}
                    jobs.append((meta, ref, preds, 700000 + 100 * seed + idx))
                for result_rows in pool.map(_score_multi_metric, jobs):
                    all_rows.extend(result_rows)
                print(f"KS_SCORE: multi-metric seed={seed} done", flush=True)
        agg = {}
        for metric_name in ("hist_12", "hist_16", "hist_24", "particle_m5000"):
            agg[metric_name] = {}
            for zone in (*ZONES_4, "all"):
                agg[metric_name][zone] = {}
                for arm in MF_ARMS:
                    vals = [r["w2"] for r in all_rows
                            if r["metric"] == metric_name and r["model"] == arm
                            and zone in ("all", r["region"])]
                    agg[metric_name][zone][arm] = float(np.mean(vals))
        write_json(multi_path, {"summary": agg, "rows": all_rows})
    record("s4_multi_metric_summary", p5.queue.read(multi_path)["summary"])

    # 4.7 Inference latency, peak VRAM, and amortization breakeven audit
    bench_path = OUT / "s4_cost_audit.json"
    if not bench_path.is_file():
        from scripts.dp_two_param import TwoParamCorrector

        mf = p5.model_for(cells, False, 88)
        dp_stub = TwoParamCorrector().cuda().eval()
        source = torch.from_numpy(np.load(DATA / "initial.npy").astype(np.float32))

        def bench(fn):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                times.append(1000.0 * (time.perf_counter() - t0))
            return {"median_ms": float(np.median(times)),
                    "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024**2))}

        def run_cal(steps):
            out = sample_two_param(mf, source, 100.0, 10.0, steps=steps)
            u, _, _ = normalize(out[None])
            return restore(u[0], spec, 100.0, 10.0)

        def run_dp():
            out = sample_two_param(mf, source, 100.0, 10.0, steps=1).cuda()
            ls = torch.full((len(out), 1), math.log10(100.0), device=out.device)
            lm = torch.full((len(out), 1), math.log10(10.0), device=out.device)
            with torch.no_grad():
                return dp_stub(out, ls, lm).cpu()

        mf_log = p5.queue.read(p5.OUT / "direct" / "seed88" / "training_log.json")
        sim_sec = float(np.median(sim_manifest["sim_seconds_samples"])) if sim_manifest["sim_seconds_samples"] else 20.0
        timings = {
            "direct_1step": bench(lambda: sample_two_param(mf, source, 100.0, 10.0, steps=1)),
            "direct_2step": bench(lambda: sample_two_param(mf, source, 100.0, 10.0, steps=2)),
            "calibrated_1step": bench(lambda: run_cal(1)),
            "calibrated_2step": bench(lambda: run_cal(2)),
            "mf_plus_dp": bench(run_dp),
        }
        cal_sec = timings["calibrated_1step"]["median_ms"] / 1000.0
        audit = {
            "n_particles": N_PARTICLES,
            "gpu_sim_median_seconds": sim_sec,
            "mf_train_seconds": float(mf_log["seconds"]),
            "timings": timings,
            "speedup_calibrated_vs_sim": float(sim_sec / cal_sec),
            "amortization_queries_mf_only": float(mf_log["seconds"] / max(sim_sec - cal_sec, 1e-6)),
        }
        write_json(bench_path, audit)
    record("s4_cost_audit", p5.queue.read(bench_path))


# ---------------------------------------------------------------------------
# Stage S5: P6 Complete 3-seed physical-space DP (seeds 89, 90; reuse 88)
# ---------------------------------------------------------------------------

def stage_s5_physical_dp(cells, regions, spec: dict) -> None:
    import torch
    from fullscale.model import sample_two_param
    from fullscale.scale_shape import normalize, restore
    from scripts.dp_two_param import TwoParamCorrector, apply_corrector

    print("KS_STAGE: S5 P6 physical-space DP completion (seeds 88, 89, 90)", flush=True)
    # 155 held-out grid (reuses moments_dp88, trains & evaluates 89 and 90)
    grid_stats = [follow.dp_pair(cells, regions, seed, calibration_study=True) for seed in SEEDS_3]
    wrapped_grid = [{"models": s} for s in grid_stats]

    # Also evaluate all 3 paired physical-space DP models on the 24 blind points
    sim_dir = OUT / "s3_simulations"
    blind_rows = blind_design()
    blind_reports = []
    for seed in SEEDS_3:
        mf = p5.model_for(cells, False, seed)
        dp_path = follow.OUT / f"moments_dp{seed}" / "direct_corrector.pt"
        saved = torch.load(dp_path, map_location="cpu", weights_only=True)
        dp = TwoParamCorrector().cuda().eval()
        dp.load_state_dict(saved["model"])
        folder = OUT / "s5_phys_dp_blind" / f"seed{seed}"

        def predict_blind(row, _mf=mf, _dp=dp):
            init, ref = _load_npz(sim_dir / "blind" / f"{row['key']}_rep0.npz")
            source = torch.from_numpy(init)
            one = sample_two_param(_mf, source, row["sigma"], row["mu"])
            two = sample_two_param(_mf, source, row["sigma"], row["mu"], steps=2)
            dp_out = torch.from_numpy(apply_corrector(_dp, one, row["sigma"], row["mu"]))
            preds = {"direct": one.numpy(), "direct_two": two.numpy(), "direct_dp": dp_out.numpy()}
            for origin, name in (("direct", "calibrated"), ("direct_two", "calibrated_two"),
                                 ("direct_dp", "dp_then_calibrated")):
                u, _, _ = normalize(torch.from_numpy(preds[origin])[None])
                preds[name] = restore(u[0], spec, row["sigma"], row["mu"]).numpy()
            meta = {"key": row["key"], "sigma": row["sigma"], "mu": row["mu"], "region": row["region"]}
            return meta, ref, preds

        blind_reports.append(evaluate_list(blind_rows, predict_blind, folder, {"seed": seed, "set": "blind24_phys_dp"}))

    record("s5_physical_dp_3seed", {
        "grid155_dp_then_cal_vs_cal": summarize_seeds(wrapped_grid, "dp_then_calibrated", "calibrated", (*ZONES_4, "all")),
        "grid155_dp_then_cal_vs_cal2": summarize_seeds(wrapped_grid, "dp_then_calibrated", "calibrated_two", (*ZONES_4, "all")),
        "grid155_direct_dp_vs_direct": summarize_seeds(wrapped_grid, "direct_dp", "direct", (*ZONES_4, "all")),
        "blind24_dp_then_cal_vs_cal": summarize_seeds(blind_reports, "dp_then_calibrated", "calibrated", (*ZONES_4, "all")),
        "blind24_dp_then_cal_vs_cal2": summarize_seeds(blind_reports, "dp_then_calibrated", "calibrated_two", (*ZONES_4, "all")),
        "blind24_direct_dp_vs_direct": summarize_seeds(blind_reports, "direct_dp", "direct", (*ZONES_4, "all")),
    })


# ---------------------------------------------------------------------------
# Stage S6: P6 Normalized-space DP (unit_dp, seeds 88, 89, 90)
# ---------------------------------------------------------------------------

def unit_dp_model_for(cells, seed: int):
    import torch
    from scripts.dp_two_param import TwoParamCorrector

    mf = p5.model_for(cells, False, seed)
    mf_path = p5.OUT / "direct" / f"seed{seed}" / "mf_two_param.pt"
    digest = hashlib.sha256(mf_path.read_bytes()).hexdigest()
    folder = OUT / "s6_unit_dp" / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "unit_corrector.pt"
    if not path.is_file():
        print(f"KS_ARM: unit_dp seed={seed}", flush=True)
        result = train_unit_corrector(mf, cells, Config(device="cuda"), seed=seed)
        model = result.pop("model")
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "seed": seed, "mf_sha256": digest,
                    "space": "unit_rms_v1", "architecture": model.architecture(), **result}, tmp)
        tmp.replace(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["mf_sha256"] != digest or saved["seed"] != seed
            or saved["total_steps"] != 90000 or saved.get("space") != "unit_rms_v1"):
        raise ValueError(f"unit_dp/MF pairing mismatch at seed {seed}")
    dp = TwoParamCorrector().cuda().eval()
    dp.load_state_dict(saved["model"])
    return mf, dp


def stage_s6_unit_dp(cells, regions, spec: dict) -> None:
    import torch
    from fullscale.model import sample_two_param
    from fullscale.scale_shape import normalize, restore
    from fullscale.train import load_cell

    print("KS_STAGE: S6 P6 normalized-space DP (unit_dp, seeds 88, 89, 90)", flush=True)
    held = [c for c in full_grid() if regions[c.key] != "train"]
    blind_rows = blind_design()
    b_rows = boundary_design()
    sim_dir = OUT / "s3_simulations"

    grid_reports, blind_reports, boundary_reports = [], [], []
    for seed in SEEDS_3:
        mf, udp = unit_dp_model_for(cells, seed)

        def all_arms(source_np: np.ndarray, sigma: float, mu: float, _mf=mf, _udp=udp):
            source = torch.from_numpy(source_np)
            one = sample_two_param(_mf, source, sigma, mu)
            two = sample_two_param(_mf, source, sigma, mu, steps=2)
            u1, _, _ = normalize(one[None])
            u2, _, _ = normalize(two[None])
            plain, renorm = apply_unit_corrector(_udp, one, spec, sigma, mu)
            return {
                "direct": one.numpy(),
                "calibrated": restore(u1[0], spec, sigma, mu).numpy(),
                "calibrated_two": restore(u2[0], spec, sigma, mu).numpy(),
                "unit_dp": plain,
                "unit_dp_renorm": renorm,
            }

        grid_reports.append(evaluate_list(
            held,
            lambda c, _fn=all_arms: (
                {"key": c.key, "sigma": c.sigma, "mu": c.mu, "region": regions[c.key]},
                load_cell(c)["clouds"]["reference"],
                _fn(load_cell(c)["clouds"]["source"], c.sigma, c.mu)),
            OUT / "s6_unit_dp_grid155" / f"seed{seed}",
            {"seed": seed, "set": "grid155_unit_dp"},
        ))

        def predict_npz(row, path, _fn=all_arms):
            init, ref = _load_npz(path)
            meta = {"key": row["key"], "sigma": row["sigma"], "mu": row["mu"], "region": row["region"]}
            return meta, ref, _fn(init, row["sigma"], row["mu"])

        blind_reports.append(evaluate_list(
            blind_rows,
            lambda r: predict_npz(r, sim_dir / "blind" / f"{r['key']}_rep0.npz"),
            OUT / "s6_unit_dp_blind24" / f"seed{seed}",
            {"seed": seed, "set": "blind24_unit_dp"},
        ))

        boundary_reports.append(evaluate_list(
            b_rows,
            lambda r: predict_npz(r, sim_dir / "boundary" / f"{r['key']}.npz"),
            OUT / "s6_unit_dp_boundary16" / f"seed{seed}",
            {"seed": seed, "set": "boundary16_unit_dp"},
        ))

    record("s6_unit_dp_3seed", {
        "grid155_unit_dp_vs_cal": summarize_seeds(grid_reports, "unit_dp", "calibrated", (*ZONES_4, "all")),
        "grid155_unit_dp_vs_cal2": summarize_seeds(grid_reports, "unit_dp", "calibrated_two", (*ZONES_4, "all")),
        "grid155_unit_dp_renorm_vs_cal2": summarize_seeds(grid_reports, "unit_dp_renorm", "calibrated_two", (*ZONES_4, "all")),
        "blind24_unit_dp_vs_cal": summarize_seeds(blind_reports, "unit_dp", "calibrated", (*ZONES_4, "all")),
        "blind24_unit_dp_vs_cal2": summarize_seeds(blind_reports, "unit_dp", "calibrated_two", (*ZONES_4, "all")),
        "blind24_unit_dp_renorm_vs_cal2": summarize_seeds(blind_reports, "unit_dp_renorm", "calibrated_two", (*ZONES_4, "all")),
        "boundary16_unit_dp_renorm_vs_cal": summarize_seeds(
            boundary_reports, "unit_dp_renorm", "calibrated", ("far_mu_high", "far_mu_low", "far_sigma", "all")),
    })


def main():
    import fcntl

    lock = p5.queue.exp.OUT.parent / ".research-wave.lock"
    if not os.path.samestat(os.fstat(9), lock.stat()):
        raise RuntimeError("expected Bitahub exclusive queue lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    OUT.mkdir(parents=True, exist_ok=True)
    finished = OUT / "overnight_finished.json"
    if finished.is_file():
        print("KS_SKIP: overnight queue already finished", p5.queue.read(finished), flush=True)
        return

    # Preflight before initializing CUDA
    p5.queue.preflight()
    cells, regions = p5.manifest()
    for seed in SEEDS_3:
        for arm in ("direct", "shape"):
            ckpt = p5.OUT / arm / f"seed{seed}" / "mf_two_param.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)

    started = time.perf_counter()
    spec = p5.model_for(cells, True, 88).moment_spec
    if spec["cells"] != [c.key for c in cells]:
        raise ValueError("moment_spec cells mismatch")

    stage_s1_extra_seeds(cells, regions, spec)
    stage_s2_capacity(cells, regions, spec)
    sim_manifest = stage_s3_simulations()
    stage_s4_p7_analysis(cells, spec, sim_manifest)
    stage_s5_physical_dp(cells, regions, spec)
    stage_s6_unit_dp(cells, regions, spec)

    elapsed_hours = (time.perf_counter() - started) / 3600.0
    record("overnight_finished", {
        "complete": True,
        "elapsed_hours": round(elapsed_hours, 3),
        "design_sha256": manifest_digest(),
        "stages": ["S1_five_seed_mf", "S2_width112", "S3_simulations_80",
                   "S4_p7_analysis", "S5_physical_dp_3seed", "S6_unit_dp_3seed"],
    })


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use the Bitahub queue with --overnight")
    main()
