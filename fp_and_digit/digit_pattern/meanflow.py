"""Conditional MeanFlow: time 1 is Gaussian noise; time 0 is MNIST particles."""
import torch
from torch import nn


class MeanFlow(nn.Module):
    def __init__(self, n_conditions, width=128, depth=4, frequencies=4,
                 condition_dim=24, initial_scale=0.45, spatial_frequencies=0):
        super().__init__()
        if min(n_conditions, width, depth, frequencies, condition_dim) < 1 or initial_scale <= 0:
            raise ValueError("Invalid MeanFlow architecture.")
        self.config = dict(n_conditions=n_conditions, width=width, depth=depth,
                           frequencies=frequencies, condition_dim=condition_dim,
                           initial_scale=initial_scale, spatial_frequencies=spatial_frequencies)
        self.n_conditions = n_conditions
        self.initial_scale = initial_scale
        self.spatial_frequencies = spatial_frequencies
        if spatial_frequencies < 0:
            raise ValueError("spatial_frequencies must be nonnegative.")
        self.register_buffer("spatial_scales", torch.pi * 2.0 ** torch.arange(spatial_frequencies), persistent=False)
        self.register_buffer("frequencies", torch.pi * 2.0 ** torch.arange(frequencies))
        self.condition_embedding = nn.Embedding(n_conditions, condition_dim)
        layers = []
        in_dim = 2 + 4 * spatial_frequencies + 2 * (1 + 2 * frequencies) + condition_dim
        for _ in range(depth):
            layers.extend([nn.Linear(in_dim, width), nn.SiLU()])
            in_dim = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 2)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def embed(self, t):
        phases = t * self.frequencies
        return torch.cat([t, phases.sin(), phases.cos()], dim=-1)

    def forward(self, z, r, t, condition):
        if z.shape[-1] != 2 or r.shape != z.shape[:-1] + (1,) or t.shape != r.shape:
            raise ValueError("Expected z[...,2], r[...,1], t[...,1].")
        if condition.shape != z.shape[:-1] or condition.dtype != torch.long:
            raise ValueError("condition must be int64 with shape z.shape[:-1].")
        s = self.initial_scale
        base = (1 - s) / (s + (1 - s) * t) * z
        spatial = z
        if self.spatial_frequencies:
            phases = (z[..., :, None] * self.spatial_scales).flatten(-2)
            spatial = torch.cat([z, phases.sin(), phases.cos()], dim=-1)
        features = torch.cat([spatial, self.embed(r), self.embed(t),
                              self.condition_embedding(condition)], dim=-1)
        return base + self.head(self.body(features))

    def endpoint(self, source, condition):
        r = torch.zeros_like(source[..., :1])
        return source - self(source, r, torch.ones_like(r), condition)

    def sample(self, source, condition, steps=16):
        """Apply average-velocity updates on an evenly spaced decreasing grid.

        steps=1 is standard one-step MeanFlow. More intervals can reduce the
        error of an imperfectly learned full-interval average velocity.
        """
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer.")
        if steps == 1:
            return self.endpoint(source, condition)
        z = source
        for index in range(steps):
            t = torch.full_like(z[..., :1], 1 - index / steps)
            r = torch.full_like(z[..., :1], 1 - (index + 1) / steps)
            z = z - (t - r) * self(z, r, t, condition)
        return z
