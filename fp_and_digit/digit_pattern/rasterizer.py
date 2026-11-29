"""Smooth, permutation-invariant particle density -> single-channel image."""
import math
import torch
from torch import nn


class GaussianRasterizer(nn.Module):
    def __init__(self, resolution=28, bandwidth_pixels=0.8, ink_scale=0.8):
        super().__init__()
        if resolution < 2 or bandwidth_pixels <= 0 or ink_scale <= 0:
            raise ValueError("Resolution >=2, positive bandwidth and ink scale required.")
        self.config = dict(resolution=resolution, bandwidth_pixels=bandwidth_pixels,
                           ink_scale=ink_scale)
        self.resolution = resolution
        self.bandwidth = bandwidth_pixels * 2.0 / resolution
        self.ink_scale = ink_scale
        # Pixel centers; x increases rightwards, y increases upwards.
        axis = (torch.arange(resolution, dtype=torch.float32) + 0.5) * 2 / resolution - 1
        self.register_buffer("x_centers", axis)
        self.register_buffer("y_centers", axis.flip(0))

    def forward(self, points):
        if points.ndim != 3 or points.shape[-1] != 2 or points.shape[1] == 0:
            raise ValueError("Expected nonempty [batch, particles, 2] coordinates.")
        h = self.bandwidth
        gx = torch.exp(-0.5 * ((points[..., 0, None] - self.x_centers) / h).square())
        gy = torch.exp(-0.5 * ((points[..., 1, None] - self.y_centers) / h).square())
        # Separable Gaussian kernels avoid allocating [B,N,H,W]. Divide by N
        # so changing the particle count does not change expected brightness.
        density = gy.transpose(1, 2).bmm(gx) / (points.shape[1] * 2 * math.pi * h * h)
        # Smooth bounded intensity; no rounding, hard histogram or image detach.
        return -torch.expm1(-self.ink_scale * density[:, None])
