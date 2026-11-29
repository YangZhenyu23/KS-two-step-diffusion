"""Balanced scalar-conditioned training, validation selection and exact restart state."""
import copy
import math
import os
from pathlib import Path
import numpy as np
import torch
from .common import rng_for, seed_for, write_json
from .data import load_cloud
from .models import meanflow_loss, generate
from .physics import condition
from .metrics import histogram_w2
from .transport import paired_cloud, sinkhorn_divergence, exact_particle_loss


def state_copy(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_checkpoint(path, state):
    tmp = Path(str(path)+".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    # Only load checkpoints produced by this project from a trusted run directory.
    return torch.load(path, map_location=device, weights_only=False)


def candidate(state, score, phase, step):
    return dict(state=state, score=float(score), phase=phase, step=int(step))


def select_corrector(identity, trained):
    improved = trained is not None and trained["score"] < identity["score"]
    return (trained if improved else identity), bool(improved)


def cosine_lr(step, total, start, end):
    fraction = min(1., step/max(1, total-1))
    return end+.5*(start-end)*(1+math.cos(math.pi*fraction))


def balanced_condition(cfg, phase, step):
    n = len(cfg.train_a)
    cycle, offset = divmod(step, n)
    return int(rng_for(cfg.seed, "condition_order", phase, cycle).permutation(n)[offset])


def torch_rng(cfg, phase, step, device):
    return torch.Generator(device=device).manual_seed(seed_for(cfg.seed, "training", phase, step))


def tensor(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def validate_models(cfg, out, mf, dp, device):
    scores, overflow = [], []
    for a in cfg.validation_a:
        cloud = load_cloud(out, "validation", a)
        y, z = generate(mf, dp, cloud["source"], a, device)
        pred = y if dp is None else z
        outside = int(np.any(np.abs(pred) > cfg.hist_halfwidth, axis=1).sum())
        outside += int(np.any(np.abs(cloud["target"]) > cfg.hist_halfwidth, axis=1).sum())
        overflow.append(outside)
        # Keep the validation metric identical for every candidate. Reject an
        # overflowing candidate; never truncate it or silently change its bins.
        scores.append(float("inf") if outside else histogram_w2(
            pred, cloud["target"], cfg.hist_bins, cfg.hist_halfwidth))
    return float(np.mean(scores)), dict(per_condition=scores, overflow=overflow,
                                        bins=cfg.hist_bins, halfwidth=cfg.hist_halfwidth)


def optimizer_for(model, cfg, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)


def gradient_update(model, optimizer, loss):
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite training objective")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def train_meanflow(cfg, out, mf, bar, device, resume=False):
    root = Path(out)/"checkpoints"
    root.mkdir(exist_ok=True)
    last_path = root/"mf_last.pt"
    steps = cfg.mf_updates_per_a*len(cfg.train_a)
    ftsteps = cfg.ft_updates_per_a*len(cfg.train_a)
    total = steps+ftsteps
    optimizer = optimizer_for(mf, cfg, cfg.mf_lr)
    history, validations, start, best, pre = [], [], 0, None, None
    if resume and last_path.exists():
        last = load_checkpoint(last_path, device)
        mf.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        history, validations, start = last["history"], last["validations"], last["completed"]
        best, pre = last["best"], last["pre"]
        bar.update(start)
    best_ft = last.get("best_ft") if resume and last_path.exists() else None
    targets = [load_cloud(out, "train", a)["target"] for a in cfg.train_a]
    pairs, current_refresh = {}, None
    if best is None:
        score, info = validate_models(cfg, out, mf, None, device)
        best = candidate(state_copy(mf), score, "initial", 0)
        validations.append(dict(step=0, phase="initial", score=score, **info))
    for step in range(start, total):
        phase = "meanflow" if step < steps else "finetune"
        local_step = step if step < steps else step-steps
        if step == steps:
            pre = copy.deepcopy(best)
            save_checkpoint(root/"mf_pre_finetune.pt", dict(config=cfg.to_dict(), **pre))
            mf.load_state_dict(best["state"])
            optimizer = optimizer_for(mf, cfg, cfg.ft_lr)
        mf.train()
        idx = balanced_condition(cfg, phase, local_step)
        a = cfg.train_a[idx]
        gen = torch_rng(cfg, phase, local_step, device)
        nrng = rng_for(cfg.seed, "minibatch", phase, local_step)
        if phase == "meanflow":
            refresh = step//cfg.pair_refresh
            if refresh != current_refresh:
                pairs, current_refresh = {}, refresh
            if idx not in pairs:
                pairs[idx] = paired_cloud(targets[idx], cfg.seed, cfg.case, a, refresh, cfg.pair_chunk)
            eps, target = pairs[idx]
            ids = nrng.integers(0, len(target), cfg.mf_batch)
            x, y = tensor(eps[ids], device), tensor(target[ids], device)
            c = torch.full((len(x), 1), float(condition(a)), device=device)
            loss, stats = meanflow_loss(mf, x, y, c, gen, cfg.endpoint_weight, cfg.adaptive_power)
            lr = cosine_lr(local_step, steps, cfg.mf_lr, cfg.mf_lr_end)
        else:
            x = torch.randn((cfg.ft_batch, 2), generator=gen, device=device)
            y = tensor(targets[idx][nrng.integers(0, len(targets[idx]), cfg.ft_batch)], device)
            c = torch.full((len(x), 1), float(condition(a)), device=device)
            loss, stats = sinkhorn_divergence(mf.sample(x, c), y, cfg)
            stats["divergence"] = float(loss.detach())
            lr = cosine_lr(local_step, ftsteps, cfg.ft_lr, cfg.ft_lr_end)
        for group in optimizer.param_groups:
            group["lr"] = lr
        norm = gradient_update(mf, optimizer, loss)
        history.append(dict(step=step+1, phase=phase, a=a, lr=lr, objective=float(loss.detach()),
                            grad_norm=norm, **stats))
        bar.set_postfix(case=cfg.case, phase=phase, loss=f"{float(loss.detach()):.3g}")
        bar.update(1)
        if (step+1) % cfg.validation_every == 0 or step+1 in {steps, total}:
            score, info = validate_models(cfg, out, mf, None, device)
            validations.append(dict(step=step+1, phase=phase, score=score, **info))
            if phase == "finetune" and (best_ft is None or score < best_ft["score"]):
                best_ft = candidate(state_copy(mf), score, phase, step+1)
                save_checkpoint(root/"mf_after_finetune.pt", dict(config=cfg.to_dict(), **best_ft))
            if score < best["score"]:
                best = candidate(state_copy(mf), score, phase, step+1)
                save_checkpoint(root/"mf_best.pt", dict(config=cfg.to_dict(), **best))
        if (step+1) % cfg.checkpoint_every == 0 or step+1 in {steps, total}:
            save_checkpoint(last_path, dict(config=cfg.to_dict(), model=state_copy(mf),
                optimizer=optimizer.state_dict(), completed=step+1, phase=phase, best=best, pre=pre, best_ft=best_ft,
                history=history, validations=validations, torch_rng=torch.get_rng_state(),
                rng_policy="sha256 namespace per phase/step; deterministic pair cache regeneration"))
    if ftsteps:
        best = best_ft
    if not np.isfinite(best["score"]):
        raise RuntimeError("No finite validation score; inspect recorded overflow counts")
    mf.load_state_dict(best["state"])
    save_checkpoint(root/"mf_selected.pt", dict(config=cfg.to_dict(), **best))
    write_json(Path(out)/"meanflow_history.json", history)
    write_json(Path(out)/"meanflow_validation.json", validations)
    return {k: v for k, v in best.items() if k != "state"}


def train_corrector(cfg, out, mf, dp, bar, device, resume=False):
    root = Path(out)/"checkpoints"
    last_path = root/"dp_last.pt"
    for p in mf.parameters():
        p.requires_grad_(False)
    mf.eval()
    total = cfg.dp_updates_per_a*len(cfg.train_a)
    optimizer = optimizer_for(dp, cfg, cfg.dp_lr)
    history, validations, start, best_trained = [], [], 0, None
    identity_score, info = validate_models(cfg, out, mf, None, device)
    identity = candidate(state_copy(dp), identity_score, "identity", 0)
    validations.append(dict(step=0, phase="identity", score=identity_score, **info))
    if resume and last_path.exists():
        last = load_checkpoint(last_path, device)
        dp.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        history, validations, start = last["history"], last["validations"], last["completed"]
        identity, best_trained = last["identity"], last["best_trained"]
        bar.update(start)
    targets = [load_cloud(out, "train", a)["target"] for a in cfg.train_a]
    for step in range(start, total):
        dp.train()
        idx = balanced_condition(cfg, "deepparticle", step)
        a = cfg.train_a[idx]
        gen = torch_rng(cfg, "deepparticle", step, device)
        nrng = rng_for(cfg.seed, "minibatch", "deepparticle", step)
        source = torch.randn((cfg.dp_batch, 2), generator=gen, device=device)
        c = torch.full((len(source), 1), float(condition(a)), device=device)
        with torch.no_grad():
            x = mf.sample(source, c)
        y = tensor(targets[idx][nrng.integers(0, len(targets[idx]), cfg.dp_batch)], device)
        corrected = dp(x, c)
        if cfg.dp_objective == "sinkhorn":
            divergence, stats = sinkhorn_divergence(corrected, y, cfg)
        else:
            divergence, stats = exact_particle_loss(corrected, y), {}
        displacement = (corrected-x).square().sum(dim=1)
        penalty = cfg.displacement_weight*displacement.mean()
        loss = divergence+penalty
        norm = gradient_update(dp, optimizer, loss)
        quantiles = torch.quantile(displacement.detach().sqrt(), torch.tensor([.5, .9, .99], device=device))
        history.append(dict(step=step+1, a=a, objective=float(loss.detach()),
            divergence=float(divergence.detach()), displacement_penalty=float(penalty.detach()),
            displacement_quantiles=quantiles.cpu().tolist(), grad_norm=norm, lr=cfg.dp_lr, **stats))
        bar.update(1)
        bar.set_postfix(case=cfg.case, loss=f"{float(loss.detach()):.3g}")
        if (step+1) % cfg.validation_every == 0 or step+1 == total:
            score, info = validate_models(cfg, out, mf, dp, device)
            validations.append(dict(step=step+1, phase="trained", score=score, **info))
            if best_trained is None or score < best_trained["score"]:
                best_trained = candidate(state_copy(dp), score, "trained", step+1)
                save_checkpoint(root/"dp_best_trained.pt", dict(config=cfg.to_dict(), **best_trained))
        if (step+1) % cfg.checkpoint_every == 0 or step+1 == total:
            save_checkpoint(last_path, dict(config=cfg.to_dict(), model=state_copy(dp),
                optimizer=optimizer.state_dict(), completed=step+1, identity=identity,
                best_trained=best_trained, history=history, validations=validations,
                torch_rng=torch.get_rng_state(), rng_policy="sha256 namespace per phase/step"))
    selected, improved = select_corrector(identity, best_trained)
    dp.load_state_dict(selected["state"])
    save_checkpoint(root/"dp_selected.pt", dict(config=cfg.to_dict(), beat_identity=improved, **selected))
    write_json(Path(out)/"deepparticle_history.json", history)
    write_json(Path(out)/"deepparticle_validation.json", validations)
    result = {k: v for k, v in selected.items() if k != "state"}
    result.update(beat_identity=improved, identity_validation_score=identity["score"],
                  best_trained_validation_score=best_trained["score"])
    return result
