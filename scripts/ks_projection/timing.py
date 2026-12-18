"""Exclusive idle-GPU CUDA-event latency and peak-memory benchmark.

Refuses to run while any other scripts.ks_projection worker is active unless --force is passed.
Excludes one-time NVRTC compilation and host-to-device setup from compute_ms; reports GPU RNG
generation time, mesh rebuild counts, force-call counts, and peak allocated memory separately.

Outputs to results/fullscale/force_projection/timing_v1/.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .adaptive import choose, project as adapt_project
from .anchors import cartesian
from .controls import compute, estimate_control, generator
from .fast import project_fast
from .field import project as field_project
from .mesh import Mesh
from .panel import CORE, PROBE, guarded
from .physics import OUT, batch_force, double, export, full_force, input_cloud, log, sha, shear, write
from .shear_step import Force, conditional_step, needs_area
from .status import processes

DEST = OUT / "timing_v1"
SPATIAL_N = (4096, 16384, 32768, 65536, 131072)
SPATIAL_CELLS = (4, 11)  # (174.0, 0.43) and (228.0, 14.7)
SPATIAL_STEPS = 32
SPATIAL_METHODS = (
    "free", "rbm8", "rbm32", "rbm128", "rbm256", "rbm512",
    "p2d8", "p8d4", "p8d8", "p32d8", "cart3", "c5m32", "c7m32",
    "cv8", "scalar8", "a8guard", "a8audit", "c7guard", "c7audit",
    "cic32", "cic64", "cubic16", "cubic24", "cubic32", "cubic48", "cubic64",
    "exact",
)
TEMPORAL_N = (4096, 65536)
TEMPORAL_STEPS = (4, 8, 16, 32, 64)
TEMPORAL_SCHEMES = ("split", "half", "heun", "shift", "sra1", "bridge0", "bridge")
TEMPORAL_SOLVERS = ("exact", "p8d8", "c7m32", "rbm128", "cubic32")


def assert_idle(force: bool) -> None:
    procs = processes() or {}
    busy = {k: v for k, v in procs.items()
            if k.split()[0] not in ("status", "timing", "check_locks")}
    if busy and not force:
        raise SystemExit(f"GPU/CPU busy with active ks_projection jobs: {busy}. Refusing to time.")


def run_spatial_gpu(p0: torch.Tensor, z: torch.Tensor, c: dict, name: str, steps: int) -> tuple[torch.Tensor, int]:
    """Run one trajectory strictly on pre-resident CUDA float64 tensors. Returns (y, rebuilds)."""
    n = len(p0)
    dt = c["T"] / steps
    sdt = c["sigma"] * dt
    hg = dt * c["g"]
    rate = math.sqrt(2.0 * c["mu"] * dt)
    p = p0.clone()
    rebuilds = 0

    if name == "free":
        for j in range(steps):
            shear(p, sdt, c["profile"])
            p = p + rate * z[j]
        return p, 0

    if name == "exact":
        for j in range(steps):
            shear(p, sdt, c["profile"])
            p = p + hg * full_force(p, c["delta"], c["kernel"]) + rate * z[j]
        return p, 0

    if name.startswith("cic") or name.startswith("cubic"):
        order = 2 if name.startswith("cic") else 4
        m = int(name[-2:])
        solver = Mesh(m, c, order)
        for j in range(steps):
            shear(p, sdt, c["profile"])
            p = p + hg * solver(p) + rate * z[j]
        return p, solver.rebuilds

    rng = generator(c["rbm"])
    if name.startswith("rbm"):
        m = int(name[3:])
        for j in range(steps):
            shear(p, sdt, c["profile"])
            perm = torch.randperm(n, device=p.device, generator=rng)
            p = p + hg * batch_force(p, perm, m, c["delta"], c["kernel"]) + rate * z[j]
        return p, 0

    if name.startswith("p"):
        m, d = map(int, name[1:].split("d"))
        for j in range(steps):
            shear(p, sdt, c["profile"])
            perm = torch.randperm(n, device=p.device, generator=rng)
            b = batch_force(p, perm, m, c["delta"], c["kernel"])
            p = p + hg * project_fast(p, b, d) + rate * z[j]
        return p, 0

    if name == "cart3":
        for j in range(steps):
            shear(p, sdt, c["profile"])
            perm = torch.randperm(n, device=p.device, generator=rng)
            b = batch_force(p, perm, 8, c["delta"], c["kernel"])
            p = p + hg * field_project(p, b, 3, "general") + rate * z[j]
        return p, 0

    if name in ("c5m32", "c7m32"):
        d = int(name[1])
        for j in range(steps):
            shear(p, sdt, c["profile"])
            perm = torch.randperm(n, device=p.device, generator=rng)
            b = batch_force(p, perm, 32, c["delta"], c["kernel"])
            p = p + hg * cartesian(p, b, d) + rate * z[j]
        return p, 0

    if name in ("cv8", "scalar8"):
        kind = name[:-1]
        probes = generator(c["rbm"] + 500000)
        for j in range(steps):
            shear(p, sdt, c["profile"])
            coeff = estimate_control(p, kind, c, 8, probes)
            perm = torch.randperm(n, device=p.device, generator=rng)
            b = batch_force(p, perm, 8, c["delta"], c["kernel"])
            if kind == "cv":
                linear = batch_force(p, perm, 8, c["delta"], "linear")
                b = b - coeff * (linear - 4.0 * (p - p.mean(0)))
            else:
                b = coeff * b
            p = p + hg * b + rate * z[j]
        return p, 0

    if name in ("a8guard", "a8audit", "c7guard", "c7audit"):
        space = name[:2]
        mode = "guard" if name.endswith("guard") else "horizon"
        guard = steps / (steps + n)
        pilot = generator(c["rbm"] + 1100000)
        for j in range(steps):
            shear(p, sdt, c["profile"])
            alpha = guard
            if mode == "horizon":
                _, a_val, _ = choose(p, c, pilot, (space,), steps, 32, 32, 32, "rows")
                alpha = a_val.clamp_min(guard)
            perm = torch.randperm(n, device=p.device, generator=rng)
            b = batch_force(p, perm, 32, c["delta"], c["kernel"])
            f = adapt_project(p, b, space)
            f = f + alpha * (b - f)
            p = p + hg * f + rate * z[j]
        return p, 0

    raise ValueError(name)


def run_temporal_gpu(p0: torch.Tensor, w: torch.Tensor, aux: torch.Tensor | None,
                     c: dict, name: str, scheme: str, steps: int, order: int = 6) -> tuple[torch.Tensor, int]:
    solver = Force(c, name)
    p = p0.clone()
    dt = c["T"] / steps
    sdt = c["sigma"] * dt
    muh = c["mu"] * dt
    std = math.sqrt(2.0 * muh)
    hg = dt * c["g"]
    use = needs_area(scheme)
    lagged = 0.0

    def drift(q):
        y = hg * solver(q)
        y[:, 0] += sdt * torch.exp(-q[:, 1].square() - q[:, 2].square())
        return y

    for j in range(steps):
        eta = std * w[j]
        A = aux[j] if use else None
        if scheme == "split":
            shear(p, sdt)
            p = p + hg * solver(p) + eta
        elif scheme == "half":
            shear(p, 0.5 * sdt)
            p = p + hg * solver(p) + eta
            shear(p, 0.5 * sdt)
        elif scheme == "heun":
            b = drift(p)
            p = p + 0.5 * (b + drift(p + b + eta)) + eta
        elif scheme == "shift":
            p = p + drift(p + 0.5 * eta + (std / math.sqrt(12.0)) * A) + eta
        elif scheme == "sra1":
            b = drift(p)
            q = p + 0.75 * (b + eta + (std / math.sqrt(3.0)) * A)
            p = p + (1.0 / 3.0) * b + (2.0 / 3.0) * drift(q) + eta
        elif scheme in ("bridge0", "bridge"):
            q = p + 0.5 * eta + (0.5 * lagged if isinstance(lagged, torch.Tensor) else 0.0)
            if use:
                q = q + (std / math.sqrt(12.0)) * A
            shear(q, 0.5 * sdt)
            lagged = hg * solver(q)
            out = p + lagged + eta
            p = conditional_step(p, out, A, muh, sdt, order)
        else:
            raise ValueError(scheme)
    return p, solver.count


def measure(fn, warmup: int, repeats: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    extra = None
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
        extra = out[1] if isinstance(out, tuple) else None
    arr = np.asarray(times, dtype=float)
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    return dict(
        median_ms=float(np.median(arr)),
        mean_ms=float(arr.mean()),
        p25_ms=float(np.percentile(arr, 25)),
        p75_ms=float(np.percentile(arr, 75)),
        min_ms=float(arr.min()),
        max_ms=float(arr.max()),
        repeats=repeats,
        warmup=warmup,
        peak_mib=peak_mib,
    ), extra


def run(force: bool = False, quick: bool = False) -> None:
    assert_idle(force)
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    warmup = 1 if quick else 3
    repeats = 3 if quick else 11
    ns = (4096, 65536) if quick else SPATIAL_N
    cells = (11,) if quick else SPATIAL_CELLS

    spatial_rows: list[dict] = []
    for n in ns:
        for cell_id in cells:
            sigma, mu = CORE[cell_id]
            c = dict(
                n=n, steps=SPATIAL_STEPS, T=0.02, dim=3, kernel="ks", delta=0.1,
                profile="gaussian", initial_law="ball", sigma=sigma, mu=mu, g=1,
                initial=99100000 + cell_id, noise=99200000 + cell_id, rbm=99300000 + cell_id,
            )
            x, z_np = input_cloud(c)
            p0 = double(x)
            z = double(z_np)
            for name in SPATIAL_METHODS:
                if name == "exact" and n >= 32768:
                    # Measure 2 steps directly (or 1 step at 131072) to keep runtime reasonable,
                    # and report both raw measured_ms and exact linear 32-step equivalent.
                    m_steps = 1 if n >= 65536 else 2
                    rep_e = 3
                    stats, rebuilds = measure(
                        lambda nm=name, ms=m_steps: run_spatial_gpu(p0, z, c, nm, ms),
                        warmup=1, repeats=rep_e,
                    )
                    scale = SPATIAL_STEPS / m_steps
                    spatial_rows.append(dict(
                        n=n, cell=cell_id, sigma=sigma, mu=mu, method=name,
                        target_steps=SPATIAL_STEPS, measured_steps=m_steps,
                        extrapolated=(m_steps != SPATIAL_STEPS),
                        median_ms=stats["median_ms"] * scale,
                        raw_median_ms=stats["median_ms"],
                        mean_ms=stats["mean_ms"] * scale,
                        p25_ms=stats["p25_ms"] * scale,
                        p75_ms=stats["p75_ms"] * scale,
                        min_ms=stats["min_ms"] * scale,
                        max_ms=stats["max_ms"] * scale,
                        repeats=rep_e, warmup=1, peak_mib=stats["peak_mib"],
                        rebuilds=rebuilds,
                    ))
                    log("TIME SPATIAL", n, cell_id, name, round(stats["median_ms"] * scale, 2), "ms (scaled)")
                else:
                    stats, rebuilds = measure(
                        lambda nm=name: run_spatial_gpu(p0, z, c, nm, SPATIAL_STEPS),
                        warmup=warmup, repeats=repeats,
                    )
                    spatial_rows.append(dict(
                        n=n, cell=cell_id, sigma=sigma, mu=mu, method=name,
                        target_steps=SPATIAL_STEPS, measured_steps=SPATIAL_STEPS,
                        extrapolated=False,
                        raw_median_ms=stats["median_ms"],
                        rebuilds=rebuilds, **stats,
                    ))
                    log("TIME SPATIAL", n, cell_id, name, round(stats["median_ms"], 2), "ms")
            del p0, z
            torch.cuda.empty_cache()

    export(DEST / "timing_spatial.csv", spatial_rows)

    temporal_rows: list[dict] = []
    t_ns = (4096,) if quick else TEMPORAL_N
    t_steps = (4, 16, 64) if quick else TEMPORAL_STEPS
    sigma, mu = CORE[11]
    for n in t_ns:
        c_base = dict(
            n=n, steps=max(t_steps), T=0.02, dim=3, kernel="ks", delta=0.1,
            profile="gaussian", initial_law="ball", sigma=sigma, mu=mu, g=1,
            initial=99400000, noise=99500000, rbm=99600000,
        )
        x, z_full = input_cloud(c_base)
        p0 = double(x)
        w_full = double(z_full)
        a_full = double(np.random.default_rng(99700000).standard_normal(z_full.shape))
        rng_gen = torch.Generator(device="cuda").manual_seed(99800000)

        for k in t_steps:
            c = dict(c_base, steps=k)
            wk, ak = w_full[:k], a_full[:k]
            rng3, _ = measure(lambda kk=k: (torch.randn((kk, n, 3), device="cuda", dtype=torch.float64, generator=rng_gen), None),
                              warmup=warmup, repeats=repeats)
            rng6, _ = measure(lambda kk=k: (torch.randn((2 * kk, n, 3), device="cuda", dtype=torch.float64, generator=rng_gen), None),
                              warmup=warmup, repeats=repeats)
            for name in TEMPORAL_SOLVERS:
                if name == "exact" and n > 4096:
                    continue
                if name == "exact" and k > 32:
                    continue
                for scheme in TEMPORAL_SCHEMES:
                    use = needs_area(scheme)
                    stats, calls = measure(
                        lambda nm=name, sc=scheme, kk=k, uu=use: run_temporal_gpu(
                            p0, wk, ak if uu else None, c, nm, sc, kk),
                        warmup=warmup, repeats=repeats,
                    )
                    rng_ms = rng6["median_ms"] if use else rng3["median_ms"]
                    temporal_rows.append(dict(
                        n=n, steps=k, method=name, scheme=scheme,
                        force_calls=calls,
                        normal_draws_per_particle=6 * k if use else 3 * k,
                        compute_median_ms=stats["median_ms"],
                        compute_p25_ms=stats["p25_ms"],
                        compute_p75_ms=stats["p75_ms"],
                        gpu_rng_median_ms=rng_ms,
                        total_median_ms=stats["median_ms"] + rng_ms,
                        peak_mib=stats["peak_mib"],
                        repeats=repeats,
                    ))
                    log("TIME TEMPORAL", n, k, name, scheme, round(stats["median_ms"], 2), "ms")
        del p0, w_full, a_full
        torch.cuda.empty_cache()

    export(DEST / "timing_temporal.csv", temporal_rows)
    write(DEST / "audit.json", dict(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
        numpy=np.__version__,
        quick=quick,
        forced=force,
        script=sha(Path(__file__)),
        files={
            "timing_spatial.csv": sha(DEST / "timing_spatial.csv"),
            "timing_temporal.csv": sha(DEST / "timing_temporal.csv"),
        },
        spatial_rows=len(spatial_rows),
        temporal_rows=len(temporal_rows),
    ))
    log("TIMING DONE", len(spatial_rows), len(temporal_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Run even if other ks_projection jobs appear active.")
    parser.add_argument("--quick", action="store_true", help="Small smoke run (N=4096, 65536 subset).")
    args = parser.parse_args()
    guarded(lambda: run(force=args.force, quick=args.quick), "timing_lock", OUT)


if __name__ == "__main__":
    main()
