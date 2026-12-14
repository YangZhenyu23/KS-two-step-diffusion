"""Train-only location/scale regression for the fixed-time 3D KS grid."""
import math

import numpy as np
import torch

from .grid import FINAL_TIME, R0

VERSION = "ks_ridge_moments_v1"


def features(sigma, mu):
    # Prior: a uniform 3-ball has E|X|²=3R²/5. Brownian diffusion
    # adds 6 mu T. Learn residuals for the interacting, sheared system.
    prior = math.sqrt(0.6 * R0**2 + 6 * mu * FINAL_TIME)
    shear = sigma * FINAL_TIME / R0
    fraction = 6 * mu * FINAL_TIME / prior**2
    return [1., shear, shear**2, fraction, shear*fraction, shear**2*fraction], prior


def fit(cells, centers, radii):
    x, prior = zip(*(features(c.sigma, c.mu) for c in cells))
    x = np.asarray(x)
    if (np.shape(centers) != (len(cells), 3) or np.shape(radii) != (len(cells),)
            or not np.isfinite(centers).all() or not np.isfinite(radii).all()
            or min(radii) <= 0):
        raise ValueError("invalid training moments")
    y = np.column_stack((centers, np.log(np.asarray(radii) / prior)))
    penalty = 1e-3 * np.diag([0, 1, 1, 1, 1, 1])
    coeff = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return {"version": VERSION, "coefficients": coeff.tolist(),
            "cells": [c.key for c in cells], "T": FINAL_TIME, "R0": R0}


def predict(spec, sigma, mu):
    if spec["version"] != VERSION or spec["T"] != FINAL_TIME or spec["R0"] != R0:
        raise ValueError("incompatible location/scale predictor")
    x, prior = features(sigma, mu)
    output = np.asarray(x) @ np.asarray(spec["coefficients"])
    return output[:3], prior * math.exp(output[3])


def normalize(targets):
    """One center and total RMS per cell, not per coordinate or mini-batch."""
    centers = targets.mean(dim=1, keepdim=True)
    centered = targets - centers
    radii = centered.square().sum(-1).mean(1).sqrt()
    if not torch.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError("degenerate target cloud")
    return centered / radii[:, None, None], centers[:, 0], radii


def restore(points, spec, sigma, mu):
    center, radius = predict(spec, sigma, mu)
    return points * radius + points.new_tensor(center)
