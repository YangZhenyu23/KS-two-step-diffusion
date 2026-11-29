"""Quasi-stationary targets in continuous physical coordinates."""
from functools import lru_cache
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import splu
from .physics import (D, ROTATION, equilibrium_density_q, killed_ou, sample_equilibrium,
                      to_q, to_x)
from .spectral import grid_operator


class Target:
    def __init__(self, case, a, mesh, box):
        self.case, self.a = case, a
        if case == "ou":
            self.mean, self.var, _, _ = killed_ou(a)
            self.covariance = ROTATION @ np.diag([self.var, D/(4*a)]) @ ROTATION.T
            self.sampler = {"method": "exact_killed_OU_Gaussian"}
            return
        axes, backward, _, _ = grid_operator(a, mesh, box, case, kill=True)
        # Inverse iteration on the backward M-matrix keeps the positive
        # eigenfunction well resolved even in cells of very small Gibbs mass.
        solve = splu(backward.tocsc()).solve
        h = np.ones(backward.shape[0])
        for it in range(200):
            new = solve(h)
            if new.min() <= 0 or not np.isfinite(new).all():
                raise RuntimeError("Nonpositive backward ground state")
            scale = new.max()
            h = new/scale
            residual = np.max(abs(backward@h - h/scale))
            if residual < 1e-9:
                break
        else:
            raise RuntimeError("Backward ground-state inverse iteration did not converge")
        self.lo, self.hi = [np.array([axis[i] for axis in axes]) for i in (0, -1)]
        self.interpolator = RegularGridInterpolator(axes, h.reshape(mesh, mesh))
        self.sampler = dict(method="continuous_Gibbs_rejection_with_interpolated_ground_state",
                            mesh=mesh, box=box, residual=residual, iterations=it+1,
                            sampler_grid_principal_rate=1/scale)

    def ground_state(self, q):
        if self.case == "ou":
            # h is proportional to QSD/Gibbs. Scaling cancels in weighted moments.
            curvature = 1/self.var-self.a/D
            peak = (self.mean/self.var)/curvature
            return np.exp(-.5*curvature*(q[:, 0]-peak)**2)
        return self.interpolator(np.clip(q, self.lo, self.hi))

    def sample(self, n, rng):
        if self.case == "ou":
            q = rng.normal(size=(n, 2))*np.sqrt([self.var, D/(4*self.a)])
            q[:, 0] += self.mean
            return to_x(q)
        out = np.empty((n, 2))
        filled = 0
        while filled < n:
            size = min(250000, max(64, 2*(n-filled)))
            proposal = sample_equilibrium(self.case, self.a, size, rng)
            accepted = proposal[rng.random(size) < self.ground_state(to_q(proposal))]
            take = min(n-filled, len(accepted))
            out[filled:filled+take] = accepted[:take]
            filled += take
        return out

    def density_shape(self, q):
        return equilibrium_density_q(q, self.a, self.case)*self.ground_state(q)


@lru_cache(maxsize=48)
def _target(case, a, mesh, box):
    return Target(case, a, mesh, box)


def target_for(cfg, a):
    return _target(cfg.case, float(a), cfg.qsd_mesh, tuple(cfg.truth_box))
