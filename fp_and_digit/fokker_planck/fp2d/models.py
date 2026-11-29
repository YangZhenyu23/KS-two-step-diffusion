"""Independent implementation of the architectures specified in the FP2D plan."""
import math
import numpy as np
import torch
from torch import nn
from .physics import condition


class TimeFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frequency", math.pi*2.**torch.arange(4))

    def forward(self, t):
        phase = t*self.frequency
        return torch.cat((t, phase.sin(), phase.cos()), dim=-1)


class ConditionMLP(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))


class MeanFlow(nn.Module):
    def __init__(self, width=64, depth=5, condition_width=16):
        super().__init__()
        self.time = TimeFeatures()
        self.condition = ConditionMLP(condition_width)
        dims = [2+18+condition_width]+[width]*depth
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))
        self.skips = nn.ModuleList(nn.Identity() if i == o else nn.Linear(i, o, bias=False)
                                   for i, o in zip(dims[:-1], dims[1:]))
        self.head = nn.Linear(width, 2)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        nn.init.normal_(self.head.weight, std=1e-3)

    def forward(self, z, r, t, c):
        h = torch.cat((z, self.time(r), self.time(t), self.condition(c)), dim=-1)
        for linear, skip in zip(self.layers, self.skips):
            h = torch.nn.functional.selu(linear(h))+skip(h)
        return self.head(h)

    def sample(self, source, c):
        zero = torch.zeros_like(c)
        return source-self(source, zero, zero+1, c)


class Corrector(nn.Module):
    def __init__(self, width=64, depth=4, condition_width=16, scale=.1):
        super().__init__()
        self.scale = scale
        self.condition = ConditionMLP(condition_width)
        self.input = nn.Sequential(nn.Linear(2+condition_width, width), nn.LayerNorm(width), nn.SiLU())
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU())
                                    for _ in range(depth))
        self.head = nn.Linear(width, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, c):
        h = self.input(torch.cat((x, self.condition(c)), dim=-1))
        for block in self.blocks:
            h = h+block(h)
        return x+self.scale*self.head(h)


def make_models(cfg, device):
    return (MeanFlow(cfg.width, cfg.mf_depth, cfg.condition_width).to(device),
            Corrector(cfg.width, cfg.dp_depth, cfg.condition_width, cfg.dp_scale).to(device))


def time_pairs(n, device, generator):
    s = torch.sigmoid(torch.randn((n, 2), device=device, generator=generator)-.4)
    r, t = s.min(dim=1).values[:, None], s.max(dim=1).values[:, None]
    choose = torch.randperm(n, device=device, generator=generator)[:n//2]
    r[choose] = t[choose]
    return r, t


def meanflow_loss(model, source, target, c, generator, endpoint_weight=1., adaptive_power=0.):
    r, t = time_pairs(len(source), source.device, generator)
    v = source-target
    z = (1-t)*target+t*source
    # Tangent (v, 0, 1); c is held fixed. Only u carries gradients in the loss.
    u, derivative = torch.func.jvp(lambda zz, rr, tt: model(zz, rr, tt, c),
                                  (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
    desired = (v-(t-r)*derivative).detach()
    error = (u-desired).square().sum(dim=1)
    weight = (error.detach()+1e-3).pow(-adaptive_power)
    weight = (weight/weight.mean()).clamp(.25, 4.)
    jvp_loss = (weight*error).sum()/weight.sum()
    endpoint = (source-model.sample(source, c)-v).square().sum(dim=1).mean()
    diagonal = (r == t).flatten()
    stats = dict(raw_equal=float(error[diagonal].mean().detach()),
                 raw_interval=float(error[~diagonal].mean().detach()),
                 endpoint=float(endpoint.detach()))
    return jvp_loss+endpoint_weight*endpoint, stats


@torch.no_grad()
def generate(mf, dp, source, a, device, batch=8192):
    mf.eval()
    if dp is not None:
        dp.eval()
    first, second = [], []
    for chunk in np.array_split(source, max(1, int(np.ceil(len(source)/batch)))):
        x = torch.as_tensor(chunk, device=device, dtype=torch.float32)
        c = torch.full((len(x), 1), float(condition(a)), device=device)
        y = mf.sample(x, c)
        first.append(y.cpu().numpy())
        if dp is not None:
            second.append(dp(y, c).cpu().numpy())
    return np.concatenate(first), np.concatenate(second) if dp is not None else None
