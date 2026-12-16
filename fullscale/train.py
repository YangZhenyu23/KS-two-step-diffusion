"""Training for the full-scale two-parameter study.

Two models are trained under the *same* protocol so the comparison isolates the
value of the second parameter:

``two``   a 7-input MeanFlow conditioned on (sigma, mu); for ``n_cells = 40`` and
          ``u`` updates per cell it runs ``40*u`` steps.
``one``   the upstream 6-input MeanFlow conditioned on sigma only; it can only be
          trained on cells with a fixed mu, so it uses the ``mu = 1`` row
          (20 cells) and runs ``20*u`` steps. Its budget per cell is identical,
          which is the only fair way to compare across different cell counts.

Memory
------
100k particles x 3 coordinates x 4 bytes = 1.2 MB per cloud. Forty training
clouds plus their targets is about 96 MB, so the whole training set stays
resident on the GPU and each step is a pure gather. Batch size 4096 is used for
100k particles (the pilot used 256 for 20k); the larger batch keeps the gradient
noise per step comparable while the per-step cost grows with N.

Checkpoint format
-----------------
A dict with ``model`` (state dict), ``architecture``, ``step``, ``cells`` (the
training keys, in order), ``sigma_grid``, ``mu_grid``, ``n_train``, ``bins`` and
``seed``. ``evaluate`` refuses to load a checkpoint whose architecture or grid
does not match, so a stale checkpoint can never be silently scored against a new
dataset.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import jvp

from .grid import DATA, MU_GRID, SIGMA_GRID, Cell, Config, ensure
from .model import (
    CONDITION_STATS, OneParamMeanflow, TwoParamMeanflow, meanflow_loss, sample_times,
    sample_times_cuda,
)


def log(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def load_cell(cell: Cell, data_dir: Path | None = None) -> dict:
    base = DATA if data_dir is None else Path(data_dir)
    path = base / "clouds" / f"{cell.key}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing cloud {path}; run fullscale.generate first")
    with np.load(path, allow_pickle=False) as values:
        clouds = {name: values[name].copy() for name in values.files if name != "meta"}
        meta = json.loads(values["meta"].item())
    return {"clouds": clouds, "meta": meta}


def load_training_tensors(cells: list[Cell], device: torch.device, *, dtype=torch.float32,
                          data_dir: Path | None = None):
    """Stack the training clouds: one shared initial (N,3), per-cell targets (K,N,3)."""
    initial = None
    targets = []
    for cell in cells:
        payload = load_cell(cell, data_dir=data_dir)
        start = payload["clouds"]["initial"]
        target = payload["clouds"]["reference"]
        if initial is None:
            initial = start
        elif not np.array_equal(initial, start):
            raise ValueError(f"{cell.key}: cells do not share one initial cloud")
        targets.append(target)
        log(f"  loaded {cell.key} sigma={cell.sigma:g} mu={cell.mu:g} "
            f"({len(target)} particles)")
    return (torch.from_numpy(initial).to(device),
            torch.from_numpy(np.stack(targets)).to(device))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _train_graphed(model, optimizer, initial, targets, log_sigma, log_mu, *,
                   n_particles, steps, batch_size, log, single_cell_batch=False,
                   max_ms_per_step=None):
    """Replay one Adam update from a CUDA graph.

    The random indices and the (r, t) pair are written into fixed GPU tensors
    before each replay, so every update is a new sample. The graph itself only
    contains the gather, the jvp, the loss, and the optimizer step. A few eager
    steps run first on a side stream so capture does not allocate.
    """
    device = initial.device
    n_cells = targets.shape[0]
    env = torch.empty(batch_size, dtype=torch.long, device=device)
    idx = torch.empty(batch_size, dtype=torch.long, device=device)
    r = torch.empty(batch_size, 1, device=device)
    t = torch.empty(batch_size, 1, device=device)

    def draw():
        # Draw the same number of random values in both arms. Only the cell
        # assignment changes; particle indices and time draws stay paired.
        cells = torch.randint(n_cells, (batch_size,), device=device)
        env.copy_(cells[:1] if single_cell_batch else cells)
        idx.copy_(torch.randint(n_particles, (batch_size,), device=device))
        sample_times_cuda(batch_size, device, out_r=r, out_t=t)

    def body():
        optimizer.zero_grad(set_to_none=False)
        x_target = targets[env, idx]
        x_source = initial[idx]
        velocity = x_source - x_target
        z = (1.0 - t) * x_target + t * x_source
        u, derivative = jvp(
            lambda zz, rr, tt: model(zz, rr, tt, log_sigma[env, None], log_mu[env, None]),
            (z, r, t),
            (velocity, torch.zeros_like(r), torch.ones_like(t)),
        )
        desired = (velocity - (t - r) * derivative).detach()
        loss, _ = meanflow_loss(u - desired)
        loss.backward()
        optimizer.step()
        return loss

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            draw()
            body()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    draw()
    with torch.cuda.graph(graph):
        loss = body()
    rows = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    for step in range(1, steps + 1):
        draw()
        graph.replay()
        if step == 1 or step % 200 == 0 or step == steps:
            value = float(loss.item())
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite loss at step {step}")
            rows.append({"step": step, "loss": value})
            log(f"  step {step}/{steps} loss={value:.6g}")
            # These logged losses already synchronise the device. The probe
            # counts towards the run budget, rather than training a second model.
            if step == 200:
                probe_start = time.perf_counter()
            elif step == 600:
                ms = (time.perf_counter() - probe_start) * 1000 / 400
                rows[-1]["probe_ms_per_step"] = ms
                log(f"  probe: {ms:.3f} ms/update, ETA {(steps-step)*ms/60000:.1f} min")
                if max_ms_per_step is not None and ms > max_ms_per_step:
                    raise RuntimeError(f"probe exceeded {max_ms_per_step} ms/update")
    torch.cuda.synchronize()
    return time.perf_counter() - started, rows


def train_two_param(
    cells: list[Cell],
    config: Config,
    out_dir: Path,
    *,
    steps: int,
    batch_size: int = 4096,
    lr: float = 1e-3,
    seed: int = 88,
    checkpoint_every: int = 0,
    conditioning: str = "log10",
    width: int = 64,
    cuda_graph: bool = False,
    single_cell_batch: bool = False,
    max_ms_per_step: float | None = None,
    shape_target: bool = False,
    data_dir: Path | None = None,
) -> dict:
    if (single_cell_batch or max_ms_per_step is not None) and not (
        cuda_graph and config.device == "cuda" and torch.cuda.is_available()
    ):
        raise ValueError("graph sampling controls require CUDA graph training")
    if max_ms_per_step is not None and (steps < 600 or max_ms_per_step <= 0):
        raise ValueError("timed graph runs need at least 600 steps and a positive limit")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    log(f"training two-parameter MeanFlow: {len(cells)} cells, {steps} steps, "
        f"batch {batch_size}, N={config.n_train}, conditioning={conditioning}")
    initial, targets = load_training_tensors(cells, device, data_dir=data_dir)

    model = TwoParamMeanflow(width=int(width), hidden_layers=3, dimension=3,
                             conditioning=conditioning).to(device)
    if shape_target:
        from .scale_shape import fit, normalize
        targets, centers, radii = normalize(targets)
        model.moment_spec = fit(cells, centers.cpu().numpy(), radii.cpu().numpy())
    # Encode each cell's parameters through the model's own conditioning, so the
    # training inputs and the inference inputs are guaranteed to be identical.
    log_sigma, log_mu = model.condition(
        torch.tensor([c.sigma for c in cells], device=device),
        torch.tensor([c.mu for c in cells], device=device),
        dtype=torch.float32, device=device)
    use_graph = bool(cuda_graph) and device.type == "cuda"
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=torch.tensor(float(lr), device=device) if use_graph else lr,
        capturable=use_graph,
    )
    rows = []
    started = time.perf_counter()
    if use_graph:
        seconds, rows = _train_graphed(
            model, optimizer, initial, targets, log_sigma, log_mu,
            n_particles=config.n_train, steps=steps, batch_size=batch_size, log=log,
            single_cell_batch=single_cell_batch, max_ms_per_step=max_ms_per_step,
        )
        path = out_dir / "mf_two_param.pt"
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        _save(path, model, cells, config, steps, seed)
        (out_dir / "training_log.json").write_text(json.dumps({
            "kind": "two_param", "steps": steps, "batch_size": batch_size, "lr": lr,
            "seconds": seconds, "rows": rows, "cells": [c.key for c in cells],
            "n_cells": len(cells), "seed": seed, "cuda_graph": True,
            "conditioning": conditioning, "warmup_updates": 3,
            "cell_sampling": "single" if single_cell_batch else "mixed",
            "ms_per_step": 1000.0 * seconds / max(steps, 1),
        }, indent=2), encoding="utf-8")
        log(f"  graphed done in {seconds:.1f}s ({1000.0 * seconds / max(steps, 1):.3f} ms/step) "
            f"-> {path.name} sha256={_sha256(path)[:16]}")
        return {"checkpoint": str(path), "sha256": _sha256(path), "steps": steps,
                "seconds": seconds, "final_loss": rows[-1]["loss"], "n_cells": len(cells),
                "cuda_graph": True}
    for step in range(1, steps + 1):
        env = torch.randint(len(cells), (1,), device=device).expand(batch_size)
        idx = torch.randint(config.n_train, (batch_size,), device=device)
        x_target = targets[env, idx]
        x_source = initial[idx]
        r, t = sample_times(batch_size)
        r, t = r.to(device), t.to(device)
        velocity = x_source - x_target
        z = (1 - t) * x_target + t * x_source
        cond_sigma = log_sigma[env, None]
        cond_mu = log_mu[env, None]
        u, derivative = jvp(
            lambda zz, rr, tt: model(zz, rr, tt, cond_sigma, cond_mu),
            (z, r, t),
            (velocity, torch.zeros_like(r), torch.ones_like(t)),
        )
        desired = (velocity - (t - r) * derivative).detach()
        loss, _ = meanflow_loss(u - desired)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == steps:
            rows.append({"step": step, "loss": float(loss.item())})
            log(f"  step {step}/{steps} loss={loss.item():.6g}")
        if checkpoint_every and step % checkpoint_every == 0 and step != steps:
            _save(out_dir / f"mf_two_param_step{step}.pt", model, cells, config, step, seed)
    seconds = time.perf_counter() - started
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    path = out_dir / "mf_two_param.pt"
    _save(path, model, cells, config, steps, seed)
    (out_dir / "training_log.json").write_text(json.dumps({
        "kind": "two_param", "steps": steps, "batch_size": batch_size, "lr": lr,
        "seconds": seconds, "rows": rows, "cells": [c.key for c in cells],
        "n_cells": len(cells), "seed": seed,
    }, indent=2), encoding="utf-8")
    log(f"  done in {seconds:.1f}s -> {path.name} sha256={_sha256(path)[:16]}")
    return {"checkpoint": str(path), "sha256": _sha256(path), "steps": steps,
            "seconds": seconds, "final_loss": rows[-1]["loss"], "n_cells": len(cells)}


def train_one_param(
    cells: list[Cell],
    config: Config,
    out_dir: Path,
    *,
    steps: int,
    batch_size: int = 4096,
    lr: float = 1e-3,
    seed: int = 88,
    allow_mixed_mu: bool = False,
    data_dir: Path | None = None,
) -> dict:
    """The upstream sigma-only architecture.

    By default the control must see exactly one mu value, which keeps it a
    genuine single-parameter model. ``allow_mixed_mu=True`` relaxes this for the
    deliberate diagnostic where the sigma-only network is trained on cells that
    carry several mu values: it then cannot fit the data by construction, and the
    resulting irreducible training error measures exactly how much information
    mu carries.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    mus = {c.mu for c in cells}
    if len(mus) != 1 and not allow_mixed_mu:
        raise ValueError("the single-parameter control must see exactly one mu value; "
                         "pass allow_mixed_mu=True only for the information-loss diagnostic")
    torch.manual_seed(seed)
    np.random.seed(seed)

    mu_label = f"mu={mus.pop()}" if len(mus) == 1 else f"{len(mus)} mixed mu values"
    log(f"training one-parameter control: {len(cells)} cells ({mu_label}), "
        f"{steps} steps, batch {batch_size}")
    initial, targets = load_training_tensors(cells, device, data_dir=data_dir)
    log_sigma = torch.tensor([math.log10(c.sigma) for c in cells],
                             dtype=torch.float32, device=device)

    model = OneParamMeanflow(width=64, hidden_layers=3, dimension=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rows = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        env = torch.randint(len(cells), (1,), device=device).expand(batch_size)
        idx = torch.randint(config.n_train, (batch_size,), device=device)
        x_target = targets[env, idx]
        x_source = initial[idx]
        r, t = sample_times(batch_size)
        r, t = r.to(device), t.to(device)
        velocity = x_source - x_target
        z = (1 - t) * x_target + t * x_source
        cond = log_sigma[env, None]
        u, derivative = jvp(lambda zz, rr, tt: model(zz, rr, tt, cond),
                            (z, r, t), (velocity, torch.zeros_like(r), torch.ones_like(t)))
        loss, _ = meanflow_loss(u - (velocity - (t - r) * derivative).detach())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == steps:
            rows.append({"step": step, "loss": float(loss.item())})
            log(f"  step {step}/{steps} loss={loss.item():.6g}")
    seconds = time.perf_counter() - started
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    path = out_dir / "mf_one_param.pt"
    torch.save({"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "architecture": model.architecture(), "step": steps,
                "cells": [c.key for c in cells], "sigma_grid": SIGMA_GRID,
                "mu_grid": MU_GRID, "n_train": config.n_train, "bins": config.bins,
                "seed": seed}, path)
    (out_dir / "training_log.json").write_text(json.dumps({
        "kind": "one_param", "steps": steps, "batch_size": batch_size, "lr": lr,
        "seconds": seconds, "rows": rows, "cells": [c.key for c in cells], "seed": seed,
    }, indent=2), encoding="utf-8")
    log(f"  done in {seconds:.1f}s -> {path.name}")
    return {"checkpoint": str(path), "sha256": _sha256(path), "steps": steps,
            "seconds": seconds, "final_loss": rows[-1]["loss"], "n_cells": len(cells)}


def _save(path: Path, model: TwoParamMeanflow, cells: list[Cell], config: Config,
          step: int, seed: int) -> None:
    torch.save({
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "moment_spec": getattr(model, "moment_spec", None),
        "architecture": {**model.architecture(),
                         "conditioning_mode": model.conditioning},
        "step": step,
        "cells": [c.key for c in cells],
        "sigma_grid": SIGMA_GRID,
        "mu_grid": MU_GRID,
        "n_train": config.n_train,
        "bins": config.bins,
        "seed": seed,
    }, path)


def load_two(path: Path, device: str = "cuda") -> TwoParamMeanflow:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    arch = payload.get("architecture", {})
    # Older checkpoints predate the conditioning field; they were all trained with
    # plain log10, so that is the correct default for them.
    mode = arch.get("conditioning_mode") or "log10"
    if "condition_mode" in arch and "log10_norm" in str(arch["condition_mode"]):
        mode = "log10_norm"
    elif "condition_mode" in arch and "unit01" in str(arch["condition_mode"]):
        mode = "unit01"
    if mode in CONDITION_STATS:
        saved = arch.get("conditioning_stats") or {}
        if any(k not in saved or not np.allclose(saved[k], v, rtol=1e-12, atol=1e-14)
               for k, v in CONDITION_STATS[mode].items()):
            raise ValueError(f"checkpoint conditioning statistics mismatch: {mode}")
    model = TwoParamMeanflow(width=arch.get("width", 64),
                             hidden_layers=arch.get("hidden_layers", 3),
                             dimension=arch.get("dimension", 3),
                             conditioning=mode)
    if payload.get("moment_spec") is not None:
        model.moment_spec = payload["moment_spec"]
        if model.moment_spec["cells"] != payload["cells"]:
            raise ValueError("moment predictor and MF training cells differ")
    model.load_state_dict(payload["model"], strict=True)
    target = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    return model.to(target).eval().requires_grad_(False), payload


def load_one(path: Path, device: str = "cuda") -> OneParamMeanflow:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    arch = payload.get("architecture", {})
    model = OneParamMeanflow(width=arch.get("width", 64),
                             hidden_layers=arch.get("hidden_layers", 3),
                             dimension=arch.get("dimension", 3))
    model.load_state_dict(payload["model"], strict=True)
    target = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    return model.to(target).eval().requires_grad_(False), payload
