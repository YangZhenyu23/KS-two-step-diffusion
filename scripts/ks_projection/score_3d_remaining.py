"""Complete panel_v1 scoring without altering any locked file.

Root cause of panelscore1 AssertionError on v148 (planar, dim=2):
  Locked field.general_geometry builds a 3D Chebyshev basis (u^i v^j w^k) on z == 0,
  where ws = cheb(0, 3) = [1, 0, -1, 0], yielding zero and collinear Gram columns.
  With reg=0, torch.linalg.solve_ex returns NaN, tripping metrics.py assert isfinite.

This non-locked companion script:
  1. Scores all remaining 60 3D cases (dim == 3) via untouched locked score.evaluate,
     completing 208/208 official locked 3D score files under panel_v1/scores/.
  2. Scores the 8 2D planar cases (dim == 2) separately under panel_v1/planar_addendum/
     across all 9 well-posed locked arms via controls.compute, plus a rank-safe
     diagnostic `cart3_lstsq`, transparently recording the locked `cart3` 2D singularity.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import torch

from .controls import compute
from .field import cheb, matrix_fit
from .metrics import cache, metrics
from .panel import PANEL, PLAN, codefiles, guarded, hash_array, inputs, levels, public, tag
from .physics import ORIGINAL, batch_force, double, log, read, sha, shear, write
from .score import SCORES, arms, evaluate, load_ref, manifest

ADDENDUM = PANEL / "planar_addendum"


def project_cart3_2d(p: torch.Tensor, b: torch.Tensor, degree: int = 3, factor: float = 1.0) -> torch.Tensor:
    """Exact 2D (k == 0) reduction of field.general_geometry for dim == 2 (z == 0)."""
    centered = p[:, :2] - p[:, :2].mean(0)
    n = centered * torch.rsqrt(5.0 * centered.square().mean(0).clamp_min(1e-20)) / factor
    w = (1.0 + n.square().sum(dim=1)).reciprocal()
    uv = n * torch.sqrt(w)[:, None]
    us, vs = cheb(uv[:, 0], degree), cheb(uv[:, 1], degree)
    x = torch.stack([us[i] * vs[j] * w for i in range(degree + 1) for j in range(degree - i + 1)], dim=1)
    x = x - x.mean(0)
    out = torch.zeros_like(b)
    out[:, :2] = matrix_fit(x, b[:, :2], reg=0.0)
    return out


def simulate_cart3_2d(x_np: np.ndarray, z_np: np.ndarray, c: dict, batch: int = 8) -> np.ndarray:
    p = double(x_np).clone()
    z = double(z_np)
    dt = c["T"] / len(z)
    q = math.sqrt(2.0 * c["mu"] * dt)
    k = c["kernel"]
    delta = float(c["delta"])
    g = c["g"]
    rng = torch.Generator(device="cuda").manual_seed(c["rbm"])
    n = len(p)
    for w in z:
        shear(p, c["sigma"] * dt, c["profile"])
        perm = torch.randperm(n, device=p.device, generator=rng)
        b = batch_force(p, perm, batch, delta, k)
        f = project_cart3_2d(p, b, degree=3)
        p = p + (g * dt) * f + q * w
    return p.cpu().numpy()


def evaluate_planar(c: dict, other: dict, label: dict, coef) -> Path:
    dest = ADDENDUM / f"{c['key']}.json"
    src, tgt = load_ref(c, label["protocol"]), load_ref(other, label["protocol"])
    assert (c["rep"] ^ 1) == other["rep"] and other["panel"] == c["panel"] and c["levels"] == other["levels"]
    x, z = inputs(c)
    assert src["initial"] == hash_array(x)
    index = {r["key"]: r for r in src["rows"]}
    files = [PANEL / "clouds" / f"{u['key']}.npz" for u in (c, other)]
    rows = []
    t0 = time.perf_counter()
    with np.load(files[0]) as f, np.load(files[1]) as h:
        for k, noise in levels(c, z):
            for g in c["magnitudes"]:
                cc = dict(c, steps=k, g=g)
                key = tag(c, g, k)
                assert index[key]["noise"] == hash_array(noise)
                dim = c["dim"]
                assert dim == 2
                assert hash_array(f[key]) == index[key]["cloud"]
                ref = cache(f[key], dim)
                ref2 = cache(h[tag(other, g, k)], dim)
                meta = dict(**public(c), g=g, level=k)
                rows.append(dict(**meta, method="reference", pred_steps=k,
                                 **metrics(ref["cloud"], ref, ref2, dim)))
                for arm in arms(c, k):
                    if arm == "cart3":
                        # Locked field.general_geometry has singular Gram on z == 0 -> NaN.
                        y_diag = simulate_cart3_2d(x, noise, cc, batch=8)
                        rows.append(dict(**meta, method="cart3_2d", pred_steps=k,
                                         **metrics(y_diag, ref, ref2, dim)))
                        continue
                    y = compute(x, noise, cc, arm, coef)
                    rows.append(dict(**meta, method=arm, pred_steps=k,
                                     **metrics(y, ref, ref2, dim)))
    sec = time.perf_counter() - t0
    write(dest, dict(
        source=src["sha256"],
        other=tgt["sha256"],
        version=sha(SCORES / "design.json"),
        addendum_script=sha(Path(__file__)),
        skipped_locked_arms=["cart3"],
        skip_reason="Locked field.general_geometry constructs 3D Chebyshev basis on z=0 (ws=[1,0,-1,0]); "
                    "Gram matrix is singular under reg=0 so torch.linalg.solve_ex yields NaN.",
        diagnostic_arms=["cart3_2d"],
        seconds=sec,
        rows=rows,
    ))
    log("PLANAR ADDENDUM", c["key"], len(rows), round(sec, 2))
    return dest


def run() -> None:
    torch.set_num_threads(1)
    plan = read(PLAN)
    assert plan["code"] == codefiles()
    spec = SCORES / "design.json"
    label = manifest()
    assert spec.exists() and label == read(spec)
    coef = read(ORIGINAL / "protocol.json")["models"]["tangent"]["coef"]
    cases = plan["cases"]

    ADDENDUM.mkdir(parents=True, exist_ok=True)
    files_3d: dict[str, str] = {}
    files_2d: dict[str, str] = {}
    for i, c in enumerate(cases):
        if c["dim"] == 3:
            evaluate(c, cases[i ^ 1], label, coef)
            path = SCORES / f"{c['key']}.json"
            files_3d[path.name] = sha(path)
        else:
            path = evaluate_planar(c, cases[i ^ 1], label, coef)
            files_2d[path.name] = sha(path)

    assert len(files_3d) == 208 and len(files_2d) == 8
    write(PANEL / "scores_3d_done.json", dict(
        protocol=sha(PLAN),
        design=sha(spec),
        script=sha(Path(__file__)),
        note="All 208 3D cases scored with untouched locked score.evaluate. "
             "The 8 2D planar cases failed in locked score.py on cart3 (singular 3D Gram on z=0) "
             "and are recorded separately in planar_addendum/done.json.",
        files=files_3d,
    ))
    write(ADDENDUM / "done.json", dict(
        protocol=sha(PLAN),
        design=sha(spec),
        script=sha(Path(__file__)),
        files=files_2d,
    ))
    log("SCORES 3D + PLANAR ADDENDUM DONE", len(files_3d), len(files_2d))


if __name__ == "__main__":
    guarded(run, "score_3d_lock")
