"""Two-condition MeanFlow for the full-scale run.

The network is the upstream MeanFlow with one extra conditioning column::

    upstream (sigma only)   Linear(6 -> 64) SELU x3  Linear(64 -> 3)
    this module             Linear(7 -> 64) SELU x3  Linear(64 -> 3)

    upstream  forward(z, r, t, sigma)         = net(cat(z, t, r, log10 sigma))
    here      forward(z, r, t, logsigma, logmu) = net(cat(z, t, r, log10 sigma, log10 mu))

Nothing else changes: same width (64), same depth (3 hidden layers), same SELU
activation, same input ordering ``(z, t, r, ...)``, same default PyTorch
initialisation, same Adam learning rate. The single-parameter control in
``fullscale.train`` uses the 6-input form, so the comparison isolates exactly one
variable: whether the network can see mu.

Endpoint convention
-------------------
The upstream training loop (``deepparticle/training/core.py:369``) is

    x0, x1 = target, initial          # x0 at t = 0, x1 at t = 1
    velocity = x1 - x0
    z = (1 - t) * x0 + t * x1

so the flow runs *target -> initial* and the sampler is ``x - u(x, r=0, t=1)``.
This module keeps that orientation exactly; ``scripts/selfcheck_two_param.py``
verifies it before every experiment.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .grid import FINAL_TIME, MU_GRID, R0, SIGMA_GRID


FACTOR_MODES = ("factor_separate", "factor_cross")


def factor_columns(logsigma, logmu, mode):
    """Matched six-column encodings; only the final two columns differ."""
    if mode not in FACTOR_MODES:
        raise ValueError(f"unknown factor mode: {mode}")
    shear = (10. ** logsigma) * (FINAL_TIME / R0)
    variance = (10. ** logmu) * (6 * FINAL_TIME)
    eta = variance / (.6 * R0**2 + variance)
    extra = ((shear.square(), eta.square()) if mode == "factor_separate"
             else (shear * eta, shear.square() * eta))
    return logsigma, logmu, shear, eta, *extra


class TwoParamMeanflow(nn.Module):
    def __init__(self, width: int = 64, hidden_layers: int = 3, dimension: int = 3,
                 conditioning: str = "log10"):
        super().__init__()
        self.width = int(width)
        self.hidden_layers = int(hidden_layers)
        self.dimension = int(dimension)
        self.conditioning = conditioning
        self.condition_mode = f"{conditioning}_sigma_{conditioning}_mu"
        self.input_features = dimension + (8 if conditioning in FACTOR_MODES else 4)
        layers: list[nn.Module] = [nn.Linear(self.input_features, width), nn.SELU()]
        for _ in range(self.hidden_layers - 1):
            layers += [nn.Linear(width, width), nn.SELU()]
        layers.append(nn.Linear(width, dimension))
        self.net = nn.Sequential(*layers)

    def forward(self, z, r, t, logsigma, logmu):
        if self.conditioning == "sigma_mask":
            logmu = torch.zeros_like(logmu)
        columns = (factor_columns(logsigma, logmu, self.conditioning)
                   if self.conditioning in FACTOR_MODES else (logsigma, logmu))
        return self.net(torch.cat((z, t, r, *columns), dim=-1))

    def condition(self, sigma, mu, *, dtype=None, device=None):
        """Encode physical (sigma, mu) into the two condition columns."""
        return encode_condition(sigma, mu, self.conditioning,
                                dtype=dtype, device=device)

    def architecture(self) -> dict:
        inputs = ["z", "t", "r", "cond_sigma", "cond_mu"]
        description = f"{self.conditioning}(sigma), {self.conditioning}(mu)"
        if self.conditioning == "sigma_mask":
            inputs[-1] = "zero"
            description = "log10(sigma), 0"
        elif self.conditioning in FACTOR_MODES:
            inputs[3:] = ["log10_sigma", "log10_mu", "S", "eta"]
            inputs += (["S^2", "eta^2"] if self.conditioning == "factor_separate"
                       else ["S*eta", "S^2*eta"])
            description = ", ".join(inputs[3:])
        return {
            "kind": "mf",
            "width": self.width,
            "hidden_layers": self.hidden_layers,
            "activation": "SELU",
            "dimension": self.dimension,
            "conditioning": description,
            "condition_mode": self.condition_mode,
            "conditioning_stats": CONDITION_STATS.get(self.conditioning),
            "input_order": inputs,
            "input_features": self.input_features,
            "profile": "fullscale_two_param",
        }


class OneParamMeanflow(nn.Module):
    """The upstream architecture verbatim: sigma is the only condition."""

    def __init__(self, width: int = 64, hidden_layers: int = 3, dimension: int = 3):
        super().__init__()
        self.width = int(width)
        self.hidden_layers = int(hidden_layers)
        self.dimension = int(dimension)
        self.condition_mode = "log10_sigma"
        layers: list[nn.Module] = [nn.Linear(dimension + 3, width), nn.SELU()]
        for _ in range(self.hidden_layers - 1):
            layers += [nn.Linear(width, width), nn.SELU()]
        layers.append(nn.Linear(width, dimension))
        self.net = nn.Sequential(*layers)

    def forward(self, z, r, t, logsigma):
        return self.net(torch.cat((z, t, r, logsigma), dim=-1))

    def architecture(self) -> dict:
        return {
            "kind": "mf",
            "width": self.width,
            "hidden_layers": self.hidden_layers,
            "activation": "SELU",
            "dimension": self.dimension,
            "conditioning": "log10(sigma)",
            "condition_mode": self.condition_mode,
            "input_order": ["z", "t", "r", "log10_sigma"],
            "input_features": self.dimension + 3,
            "profile": "fullscale_one_param_control",
        }


def sample_times_cuda(batch: int, device, mean: float = -0.4, std: float = 1.0,
                      out_r=None, out_t=None):
    """Same distribution as ``sample_times``, drawn on the GPU.

    The numpy sampler copies two tensors to the device on every update. On a
    small network that copy is most of the step. Drawing here keeps the update
    rule: sigmoid of two normals, the larger is ``t``, and half the batch lies
    on the diagonal ``r = t``.
    """
    samples = torch.randn(batch, 2, device=device) * std + mean
    samples = torch.sigmoid(samples)
    t = torch.maximum(samples[:, 0], samples[:, 1])
    r = torch.minimum(samples[:, 0], samples[:, 1])
    selected = torch.randperm(batch, device=device)[: batch // 2]
    r = r.clone()
    r[selected] = t[selected]
    r = r[:, None]
    t = t[:, None]
    if out_r is None:
        return r, t
    out_r.copy_(r)
    out_t.copy_(t)
    return out_r, out_t


def sample_times(batch: int, mean: float = -0.4, std: float = 1.0):
    """Upstream time-pair sampler, reproduced exactly.

    Two standard normals are squashed through a sigmoid; the larger becomes ``t``
    and the smaller ``r``. Half the batch is set to ``r = t`` so the network also
    sees the diagonal where the MeanFlow identity degenerates to a velocity.
    """
    samples = np.random.randn(batch, 2).astype(np.float32) * std + mean
    samples = 1.0 / (1.0 + np.exp(-samples))
    t = np.maximum(samples[:, 0], samples[:, 1])
    r = np.minimum(samples[:, 0], samples[:, 1])
    selected = np.random.permutation(batch)[: batch // 2]
    r[selected] = t[selected]
    return torch.from_numpy(r[:, None]), torch.from_numpy(t[:, None])


# ---------------------------------------------------------------- conditioning ---
# The two physical parameters live on different scales: sigma spans 10..200 and mu
# spans 0.1..10, so raw values differ by a factor of ~20 and the ranges by ~200.
# Feeding them raw would let one axis dominate the first linear layer. The
# encodings below are all O(1) and all cost exactly nothing at inference time, so
# the choice is purely about conditioning quality (scripts/check_conditioning.py).
#
# Historical affine transform. Never reinterpret an existing log10_norm checkpoint.
_GRID_LOG_SIGMA_MEAN = 1.6505
_GRID_LOG_SIGMA_SD = 0.4046
_GRID_LOG_MU_MEAN = 0.0
_GRID_LOG_MU_SD = 0.5903


def _stats(first, second):
    return {"mean": [float(np.mean(x)) for x in (first, second)],
            "sd": [float(np.std(x, ddof=0)) for x in (first, second)]}


# Fixed design coordinates only; no validation clouds or target moments.
CONDITION_STATS = {
    "zscore_grid_v2": _stats(np.log10(SIGMA_GRID), np.log10(MU_GRID)),
    "physical_zscore": _stats(np.asarray(SIGMA_GRID) * FINAL_TIME / R0,
                              np.sqrt(2 * np.asarray(MU_GRID) * FINAL_TIME) / R0),
}
CONDITIONING_MODES = ("log10", "log10_norm", "unit01", *CONDITION_STATS)


def encode_condition(sigma, mu, mode: str = "log10", *, dtype=None, device=None):
    """Map physical parameters to the network's conditioning features.

    ``log10``      log10 of each parameter -- cheap, but the two axes keep a mean
                   offset of 2.0 and unequal spreads (sd ratio 0.57).
    ``log10_norm`` legacy fixed affine rescaling, not a grid z-score.
    ``unit01``     linear map of each log axis onto [0, 1].
    ``zscore_grid_v2`` grid population z-scores of both log parameters.
    ``physical_zscore`` grid population z-scores of S, G at fixed T and R0.

    All modes return two scalars; round-five ablations mask or expand them
    inside the map, identically for training and sampling.
    """
    import torch as _torch

    s = _torch.as_tensor(sigma, dtype=dtype, device=device)
    m = _torch.as_tensor(mu, dtype=dtype, device=device)
    if mode == "physical_zscore":
        ls, lm = s * FINAL_TIME / R0, _torch.sqrt(2 * m * FINAL_TIME) / R0
    else:
        ls, lm = _torch.log10(s), _torch.log10(m)
    if mode in CONDITION_STATS:
        stats = CONDITION_STATS[mode]
        return ((ls - stats["mean"][0]) / stats["sd"][0],
                (lm - stats["mean"][1]) / stats["sd"][1])
    if mode in ("log10", "sigma_mask", *FACTOR_MODES):
        return ls, lm
    if mode == "log10_norm":
        return ((ls - _GRID_LOG_SIGMA_MEAN) / _GRID_LOG_SIGMA_SD,
                (lm - _GRID_LOG_MU_MEAN) / _GRID_LOG_MU_SD)
    if mode == "unit01":
        # log ranges of the grid: sigma 1.0..2.301, mu -1.0..1.0
        return (ls - 1.0) / (2.30103 - 1.0), (lm + 1.0) / 2.0
    raise ValueError(f"unknown conditioning mode {mode}")


def meanflow_loss(error: torch.Tensor):
    if error.ndim != 2 or min(error.shape) == 0:
        raise ValueError("MF error must have shape (nonempty batch, vector dimension)")
    squared = error.square().sum(-1)
    return squared.mean(), squared


@torch.no_grad()
def sample_two_param(model: TwoParamMeanflow, source: torch.Tensor, sigma: float, mu: float,
                     steps: int = 1) -> torch.Tensor:
    """One-step (``steps=1``) or two-step (``steps=2``) generation.

    ``steps=1`` reproduces the upstream one-step sampler: ``x - u(x, 0, 1)``.
    ``steps=2`` splits [0, 1] into [0.5, 1] and [0, 0.5], each applied with the
    interval length as the step size, matching the upstream two-step schedule.
    """
    device = next(model.parameters()).device
    x = source.detach().to(device)
    batch = len(x)
    conditioning = getattr(model, "conditioning", "log10")
    sigma_t = torch.as_tensor(float(sigma), dtype=x.dtype, device=device)
    mu_t = torch.as_tensor(float(mu), dtype=x.dtype, device=device)
    cs, cm = encode_condition(sigma_t, mu_t, conditioning, dtype=x.dtype, device=device)
    logsigma = cs.expand(batch, 1)
    logmu = cm.expand(batch, 1)
    if steps == 1:
        t = torch.ones(batch, 1, dtype=x.dtype, device=device)
        r = torch.zeros(batch, 1, dtype=x.dtype, device=device)
        x = x - model(x, r, t, logsigma, logmu)
    elif steps == 2:
        for t_hi, t_lo in ((1.0, 0.5), (0.5, 0.0)):
            t = torch.full((batch, 1), float(t_hi), dtype=x.dtype, device=device)
            r = torch.full((batch, 1), float(t_lo), dtype=x.dtype, device=device)
            x = x - (float(t_hi) - float(t_lo)) * model(x, r, t, logsigma, logmu)
    else:
        raise ValueError("steps must be 1 or 2")
    if getattr(model, "moment_spec", None) is not None:
        from .scale_shape import restore
        x = restore(x, model.moment_spec, sigma, mu)
    return x.cpu()


@torch.no_grad()
def sample_one_param(model: OneParamMeanflow, source: torch.Tensor, sigma: float) -> torch.Tensor:
    device = next(model.parameters()).device
    x = source.detach().to(device)
    batch = len(x)
    r = torch.zeros(batch, 1, dtype=x.dtype, device=device)
    t = torch.ones(batch, 1, dtype=x.dtype, device=device)
    logsigma = torch.full((batch, 1), math.log10(float(sigma)), dtype=x.dtype, device=device)
    return (x - model(x, r, t, logsigma)).cpu()
