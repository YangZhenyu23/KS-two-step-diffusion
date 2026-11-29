"""Checkpoint mapping and batched corrector inference."""
from pathlib import Path
import numpy as np
import torch
from .common import Timer
from .models import make_models, generate
from .physics import condition
from .training import load_checkpoint


@torch.no_grad()
def correct_cloud(dp, x, a, device):
    dp.eval()
    output = []
    for i in range(0, len(x), 8192):
        batch = torch.as_tensor(x[i:i+8192], dtype=torch.float32, device=device)
        c = torch.full((len(batch), 1), float(condition(a)), device=device)
        output.append(dp(batch, c).cpu().numpy())
    return np.concatenate(output)


def stage_models(cfg, out, mf, device):
    stages = {"mf": mf}
    if not cfg.ft_updates_per_a:
        return stages, "mf"
    baseline, _ = make_models(cfg, device)
    pre = load_checkpoint(Path(out) / "checkpoints" / "mf_pre_finetune.pt")
    baseline.load_state_dict(pre["state"])
    return {"mf": baseline, "mf_ft": mf}, "mf_ft"


def clouds_timed(stages, selected_key, dp, source, a, device):
    result, times = {}, {}
    for name, model in stages.items():
        with Timer(device) as elapsed:
            result[name], _ = generate(model, None, source, a, device)
        times[name] = elapsed.seconds
    with Timer(device) as elapsed:
        result["dp"] = correct_cloud(dp, result[selected_key], a, device)
    times["dp"] = times[selected_key]+elapsed.seconds
    return result, times
