"""Exploratory Q4 study: equal-call, equal-RNG, and Gaussian-convolution temporal integration.

Answers open_questions.md Q4 on fresh independent paths (disjoint from time_pilot.csv and panel_v1):
  1. Does Brownian-bridge shear quadrature (`bridge`) beat `split`, `half`, `heun`, `shift`, `sra1`,
     and `bridge0` at equal steps K, equal force calls C, AND equal normal RNG budget R
     (6 normals/step for `shift`/`sra1`/`bridge` vs 3 normals/step for `split`/`half`/`heun`/`bridge0`)?
  2. Does replacing the raw cubic particle-mesh kernel with Gaussian-convolved `HeatMesh`
     (pair-difference smoothing std ell_pair_za = sqrt(4*mu*h/15) for (Z,A)-conditioned bridge,
     single-particle std ell_single_za = sqrt(2*mu*h/15), and pair-difference std
     ell_pair_z = sqrt(2*mu*h/3) for Z-only bridge0)
     improve or degrade accuracy at coarse steps?
  3. Non-Gaussian shear boundary counterexamples (`tilted` + `lobes`, `lorentz` + `ball`) where
     the closed-form Gaussian bridge expectation does not directly apply.

Outputs to results/fullscale/force_projection/time_budget_v1/.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import time

import numpy as np
import torch

from .gaussian_force import HeatMesh, Lookup
from .metrics import projected, projection_distance
from .panel import guarded
from .physics import OUT, double, export, full_force, input_cloud, log, sha, shear, write
from .shear_step import Force, conditional_step, drivers, integrate, needs_area
from .status import processes
import os


def assert_idle(force: bool) -> None:
    mine = {os.getpid(), os.getppid()}
    procs = processes() or {}
    busy = {}
    for k, pids in procs.items():
        if k.split()[0] in ("status", "check_locks"):
            continue
        others = [p for p in pids if p not in mine]
        if others:
            busy[k] = others
    if busy and not force:
        raise SystemExit(f"GPU/CPU busy with active ks_projection jobs: {busy}. Refusing to run Q4 study.")

DEST = OUT / "time_budget_v1"
GAUSS_PARAMS = (
    (174.0, 0.43),
    (174.0, 6.6),
    (228.0, 0.43),
    (228.0, 14.7),
)
STEPS_GRID = (4, 8, 16, 32, 64)
REF_STEPS = 512
N_PART = 4096
N_REPS = 2


def integrate_heat_bridge(x, z, a, c, mesh_m: int, ell: float, scheme: str = "bridge", order: int = 6):
    """Run bridge / bridge0 using Gaussian-convolved HeatMesh interaction force."""
    p = double(x).clone()
    w = double(z)
    use = needs_area(scheme)
    aux = double(a) if use else None
    k = len(z)
    dt = c["T"] / k
    sdt = c["sigma"] * dt
    muh = c["mu"] * dt
    std = math.sqrt(2.0 * muh)
    hg = dt * c["g"]
    lookup = Lookup(ell, c["delta"], c["kernel"])
    solver = HeatMesh(mesh_m, c, lookup, order=4)
    lagged = 0.0
    for j in range(k):
        eta = std * w[j]
        A = aux[j] if use else None
        q = p + 0.5 * eta + (0.5 * lagged if isinstance(lagged, torch.Tensor) else 0.0)
        if use:
            q = q + (std / math.sqrt(12.0)) * A
        shear(q, 0.5 * sdt)
        lagged = hg * solver(q)
        out = p + lagged + eta
        p = conditional_step(p, out, A, muh, sdt, order)
    y = p.cpu().numpy()
    assert np.isfinite(y).all()
    return y, k, solver.rebuilds


def integrate_general(x, z, a, c, scheme: str):
    """Exact all-pairs temporal integrator supporting arbitrary shear profiles (tilted, lorentz)."""
    p = double(x).clone()
    w = double(z)
    use = scheme in ("sra1", "shift")
    aux = double(a) if use else None
    k = len(z)
    dt = c["T"] / k
    sdt = c["sigma"] * dt
    std = math.sqrt(2.0 * c["mu"] * dt)
    hg = dt * c["g"]
    prof = c["profile"]
    calls = 0

    def drift(q):
        nonlocal calls
        calls += 1
        y = hg * full_force(q, c["delta"], c["kernel"])
        tmp = q.clone()
        shear(tmp, sdt, prof)
        y += (tmp - q)
        return y

    for j in range(k):
        eta = std * w[j]
        if scheme == "split":
            shear(p, sdt, prof)
            calls += 1
            p = p + hg * full_force(p, c["delta"], c["kernel"]) + eta
        elif scheme == "half":
            shear(p, 0.5 * sdt, prof)
            calls += 1
            p = p + hg * full_force(p, c["delta"], c["kernel"]) + eta
            shear(p, 0.5 * sdt, prof)
        elif scheme == "heun":
            b = drift(p)
            p = p + 0.5 * (b + drift(p + b + eta)) + eta
        elif scheme == "shift":
            p = p + drift(p + 0.5 * eta + (std / math.sqrt(12.0)) * aux[j]) + eta
        elif scheme == "sra1":
            b = drift(p)
            q = p + 0.75 * (b + eta + (std / math.sqrt(3.0)) * aux[j])
            p = p + (1.0 / 3.0) * b + (2.0 / 3.0) * drift(q) + eta
        else:
            raise ValueError(scheme)
    y = p.cpu().numpy()
    assert np.isfinite(y).all()
    return y, calls


def score(pred: np.ndarray, ref: np.ndarray, rays) -> dict:
    err = pred - ref
    return dict(
        path=float(np.sqrt(np.mean(np.sum(err * err, axis=1)))),
        dx=float(err[:, 0].mean()),
        abs_dx=float(abs(err[:, 0].mean())),
        axial=float(np.sqrt(np.mean((np.sort(pred[:, 0]) - np.sort(ref[:, 0])) ** 2))),
        sw=float(projection_distance(projected(pred, 3), rays, 3)),
    )


def aggregate(rows: list[dict], group_cols: tuple[str, ...]) -> list[dict]:
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in group_cols)].append(r)
    out = []
    for key, sub in sorted(buckets.items()):
        rec = dict(zip(group_cols, key))
        rec["count"] = len(sub)
        for fld in ("path", "abs_dx", "dx", "axial", "sw", "seconds"):
            vals = np.array([r[fld] for r in sub], dtype=float)
            rec[fld] = float(vals.mean())
            rec[f"{fld}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(rec)
    return out


def run(force: bool = False, quick: bool = False) -> None:
    assert_idle(force)
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    params = GAUSS_PARAMS[:2] if quick else GAUSS_PARAMS
    n_reps = 1 if quick else N_REPS
    ref_k = 128 if quick else REF_STEPS
    steps_grid = (4, 8, 16) if quick else STEPS_GRID

    rows: list[dict] = []
    ref_checks: list[dict] = []
    idx = 0
    for pid, (sigma, mu) in enumerate(params):
        for rep in range(n_reps):
            base_c = dict(
                sigma=sigma, mu=mu, n=N_PART, T=0.02, steps=ref_k,
                profile="gaussian", dim=3, initial_law="ball", kernel="ks", delta=0.1,
                initial=79501000 + pid * 10 + rep,
                noise=79502000 + pid * 10 + rep,
                rbm=79504000 + pid * 10 + rep,
            )
            x, z = input_cloud(base_c)
            a = np.random.default_rng(79503000 + pid * 10 + rep).standard_normal(z.shape)
            for g in (1, -1):
                c = dict(base_c, g=g)
                t0 = time.perf_counter()
                ref, _ = integrate(x, z, a, c, "exact", "sra1")
                rays = projected(ref, 3)
                wh, ah = drivers(z, a, ref_k // 2)
                ref_half, _ = integrate(x, wh, ah, c, "exact", "sra1")
                adj = float(np.linalg.norm(ref - ref_half) / math.sqrt(len(ref)))
                ref_checks.append(dict(
                    case=idx, cell=pid, rep=rep, sigma=sigma, mu=mu, g=g,
                    ref_steps=ref_k, adj_half_rms=adj, seconds=time.perf_counter() - t0,
                ))
                log("Q4 REF", idx, sigma, mu, g, f"adj={adj:.3e}", round(time.perf_counter() - t0, 1))

                for k in steps_grid:
                    w, b = drivers(z, a, k)
                    h = c["T"] / k
                    # Standard methods via locked shear_step.integrate
                    for method in ("exact", "p8d8", "c7m32", "rbm128", "cubic32"):
                        if method == "exact" and k > 32:
                            continue
                        schemes = (
                            ("em", "split", "half", "heun", "shift", "sra1",
                             "bridge0", "bridge_left", "bridge_nolag", "bridge")
                            if method == "exact"
                            else ("split", "half", "shift", "sra1", "bridge0", "bridge")
                        )
                        for sc in schemes:
                            t1 = time.perf_counter()
                            pred, calls = integrate(x, w, b, c, method, sc)
                            sec = time.perf_counter() - t1
                            rng_per_p = 6 * k if needs_area(sc) else 3 * k
                            rows.append(dict(
                                case=idx, cell=pid, rep=rep, sigma=sigma, mu=mu, g=g,
                                steps=k, force_calls=calls, normal_draws_per_particle=rng_per_p,
                                method=method, scheme=sc, ell=0.0, seconds=sec,
                                **score(pred, ref, rays),
                            ))

                    # Gaussian-convolved HeatMesh exploratory comparisons
                    # Single-particle conditional variance integrated over [0,1]:
                    #   given Z:     2*mu*h * int_0^1 t(1-t) dt = mu*h/3      -> pair diff var = 2*mu*h/3
                    #   given (Z,A): 2*mu*h * int_0^1 t(1-t)(1-3t(1-t)) dt = 2*mu*h/15 -> pair diff var = 4*mu*h/15
                    ell_pair_z = math.sqrt(2.0 * mu * h / 3.0)
                    ell_single_za = math.sqrt(2.0 * mu * h / 15.0)
                    ell_pair_za = math.sqrt(4.0 * mu * h / 15.0)
                    for label, mm, ell_v, sc in (
                        ("heat32_pair_z", 32, ell_pair_z, "bridge0"),
                        ("heat32_single_za", 32, ell_single_za, "bridge"),
                        ("heat32_pair_za", 32, ell_pair_za, "bridge"),
                        ("heat48_pair_za", 48, ell_pair_za, "bridge"),
                    ):
                        t1 = time.perf_counter()
                        pred, calls, _ = integrate_heat_bridge(x, w, b, c, mm, ell_v, sc)
                        sec = time.perf_counter() - t1
                        rng_per_p = 6 * k if needs_area(sc) else 3 * k
                        rows.append(dict(
                            case=idx, cell=pid, rep=rep, sigma=sigma, mu=mu, g=g,
                            steps=k, force_calls=calls, normal_draws_per_particle=rng_per_p,
                            method=label, scheme=sc, ell=ell_v, seconds=sec,
                            **score(pred, ref, rays),
                        ))
                idx += 1
                export(DEST / "rows.csv", rows)

    # Part B: Non-Gaussian shear boundary counterexample check (exact all-pairs)
    ng_rows: list[dict] = []
    ng_ref_k = 128 if quick else 256
    ng_steps = (4, 8, 16) if quick else (4, 8, 16, 32)
    ng_specs = (
        ("tilted", "lobes", 174.0, 6.6),
        ("lorentz", "ball", 174.0, 6.6),
    )
    ng_idx = 0
    for sid, (prof, law, sigma, mu) in enumerate(ng_specs):
        for rep in range(n_reps):
            base_c = dict(
                sigma=sigma, mu=mu, n=N_PART, T=0.02, steps=ng_ref_k,
                profile=prof, dim=3, initial_law=law, kernel="ks", delta=0.1,
                initial=79601000 + sid * 10 + rep,
                noise=79602000 + sid * 10 + rep,
                rbm=79604000 + sid * 10 + rep,
            )
            x, z = input_cloud(base_c)
            a = np.random.default_rng(79603000 + sid * 10 + rep).standard_normal(z.shape)
            for g in (1, -1):
                c = dict(base_c, g=g)
                ref, _ = integrate_general(x, z, a, c, "sra1")
                rays = projected(ref, 3)
                for k in ng_steps:
                    w, b = drivers(z, a, k)
                    for sc in ("split", "half", "heun", "shift", "sra1"):
                        t1 = time.perf_counter()
                        pred, calls = integrate_general(x, w, b, c, sc)
                        sec = time.perf_counter() - t1
                        rng_per_p = 6 * k if sc in ("shift", "sra1") else 3 * k
                        ng_rows.append(dict(
                            case=ng_idx, profile=prof, initial_law=law, rep=rep,
                            sigma=sigma, mu=mu, g=g, steps=k, force_calls=calls,
                            normal_draws_per_particle=rng_per_p, scheme=sc, seconds=sec,
                            **score(pred, ref, rays),
                        ))
                ng_idx += 1

    export(DEST / "nongauss_rows.csv", ng_rows)
    export(DEST / "ref_checks.csv", ref_checks)
    export(DEST / "summary_by_steps.csv", aggregate(rows, ("g", "method", "scheme", "steps", "force_calls", "normal_draws_per_particle")))
    export(DEST / "summary_by_calls.csv", aggregate(rows, ("g", "force_calls", "method", "scheme", "steps", "normal_draws_per_particle")))
    export(DEST / "summary_by_rng.csv", aggregate(rows, ("g", "normal_draws_per_particle", "method", "scheme", "steps", "force_calls")))
    export(DEST / "nongauss_summary.csv", aggregate(ng_rows, ("profile", "initial_law", "g", "scheme", "steps", "force_calls", "normal_draws_per_particle")))

    file_names = (
        "rows.csv", "nongauss_rows.csv", "ref_checks.csv",
        "summary_by_steps.csv", "summary_by_calls.csv", "summary_by_rng.csv", "nongauss_summary.csv",
    )
    write(DEST / "audit.json", dict(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        quick=quick,
        forced=force,
        n=N_PART,
        ref_steps=ref_k,
        nongauss_ref_steps=ng_ref_k,
        gauss_rows=len(rows),
        nongauss_rows=len(ng_rows),
        max_ref_adj_rms=max(r["adj_half_rms"] for r in ref_checks),
        code={k: sha(Path(__file__).with_name(f"{k}.py"))
              for k in ("time_budget_study", "shear_step", "gaussian_force")},
        files={fn: sha(DEST / fn) for fn in file_names},
        note="Exploratory Q4 budget study on fresh seeds 7950xxxx/7960xxxx. "
             "Reports equal-step, equal-force-call, and equal-RNG-draw summaries separately by sign.",
    ))
    log("TIME BUDGET STUDY DONE", len(rows), len(ng_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    guarded(lambda: run(force=args.force, quick=args.quick), "time_budget_lock", OUT)


if __name__ == "__main__":
    main()
