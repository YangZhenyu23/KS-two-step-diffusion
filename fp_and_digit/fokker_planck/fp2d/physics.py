"""Equilibrium samplers and physical SDEs, independent of transport training."""
from functools import lru_cache
import numpy as np
from scipy.integrate import quad, cumulative_trapezoid
from scipy.special import ndtr

from .config import A_MIN, A_MAX

D = .2
THETA = np.pi / 4
ROTATION = np.array([[np.cos(THETA), -np.sin(THETA)],
                     [np.sin(THETA), np.cos(THETA)]])


def to_q(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("Native 2D arrays must have shape (N, 2)")
    return x @ ROTATION


def to_x(q):
    return np.asarray(q) @ ROTATION.T


def potential_q(q, a, case):
    s, t = np.asarray(q).T
    if case == "ou":
        return .5 * a * (s*s + 4*t*t)
    if case == "doublewell":
        return a * ((s*s - 1)**2 / 4 + (t - .5*s)**2)
    raise ValueError(case)


def gradient_q(q, a, case):
    s, t = np.asarray(q).T
    if case == "ou":
        return a * q * np.array([1., 4.])
    return a * np.column_stack((s**3 - .5*s - t, 2*t - s))


def covariance_ou(a):
    return ROTATION @ np.diag([D/a, D/(4*a)]) @ ROTATION.T


def condition(a):
    """One scalar, fixed log10 transform; extrapolation is deliberately unclipped."""
    a = np.asarray(a)
    if np.any(a <= 0):
        raise ValueError("a must be positive")
    return 2 * np.log10(a/A_MIN) / np.log10(A_MAX/A_MIN) - 1


@lru_cache(maxsize=256)
def marginal_table(a):
    a = float(a)
    def density(s):
        return np.exp(-a*(s*s-1)**2/(4*D))
    half = 2.
    while True:
        z, err = quad(density, -half, half, epsabs=1e-13, epsrel=1e-12, limit=200)
        tail, tailerr = quad(density, half, np.inf, epsabs=1e-13, epsrel=1e-12)
        if 2*(tail+tailerr)/z < 1e-10:
            break
        half *= 1.25
    previous = None
    size = 2049
    while True:
        grid = np.linspace(-half, half, size)
        cdf = cumulative_trapezoid(density(grid), grid, initial=0.)
        zn = float(cdf[-1])
        cdf /= zn
        change = np.inf if previous is None else float(np.max(np.abs(cdf[::2]-previous)))
        zerr = abs(zn-z)/z
        if change < 1e-8 and zerr < 1e-8:
            break
        if size >= 1048577:
            raise RuntimeError("Double-well CDF refinement failed")
        previous = cdf
        size = 2*size-1
    keep = np.r_[True, np.diff(cdf) > 0]
    meta = dict(halfwidth=half, nodes=size, omitted_tail_bound=2*(tail+tailerr)/z,
                cdf_refinement_change=change, normalization_relative_error=zerr,
                quadrature_absolute_error=err, normalization=z)
    return grid[keep], cdf[keep], meta


def sample_equilibrium(case, a, n, rng):
    if n <= 0:
        raise ValueError("n must be positive")
    if case == "ou":
        q = rng.normal(size=(n, 2)) * np.sqrt([D/a, D/(4*a)])
    elif case == "doublewell":
        grid, cdf, _ = marginal_table(float(a))
        s = np.interp(rng.random(n), cdf, grid)
        q = np.column_stack([s, .5*s + np.sqrt(D/(2*a))*rng.normal(size=n)])
    else:
        raise ValueError(case)
    return to_x(q)


def equilibrium_density_q(q, a, case):
    if case == "ou":
        z = np.pi * D / a
    else:
        z = marginal_table(float(a))[2]["normalization"] * np.sqrt(np.pi*D/a)
    return np.exp(-potential_q(q, a, case)/D)/z


def omitted_mass(a, box, case):
    if case == "ou":
        return 1 - np.prod(2*ndtr(np.array(box)/np.sqrt([D/a, D/(4*a)]))-1)
    z = marginal_table(float(a))[2]["normalization"]
    sd = np.sqrt(D/(2*a))
    def integrand(s):
        return (np.exp(-a*(s*s-1)**2/(4*D))/z *
                (ndtr((box[1]-.5*s)/sd)-ndtr((-box[1]-.5*s)/sd)))
    mass, _ = quad(integrand, -box[0], box[0], epsabs=1e-12)
    return max(0., 1.-mass)


def physical_step(q, a, dt, rng, case):
    """Exact OU or drift-implicit Euler for the coupled quartic potential.

    Eliminating q2 gives a monotone cubic for q1 when dt*a < 1.
    This is a physical-time step, unrelated to MeanFlow (r,t).
    """
    noise = rng.normal(size=q.shape)
    if case == "ou":
        rate = a*np.array([1., 4.])
        decay = np.exp(-rate*dt)
        return q*decay + noise*np.sqrt(D/rate*(-np.expm1(-2*rate*dt)))
    h = a*dt
    if h >= 1:
        raise ValueError("Implicit solver requires a*dt < 1 for unique root")
    rhs = q + np.sqrt(2*D*dt)*noise
    c = 1 - .5*h - h*h/(1+2*h)
    b = rhs[:, 0] + h*rhs[:, 1]/(1+2*h)
    s = rhs[:, 0].copy()
    for _ in range(30):
        delta = (h*s**3 + c*s - b)/(3*h*s*s+c)
        s -= delta
        if np.max(np.abs(delta)) < 1e-11:
            break
    else:
        raise RuntimeError("Implicit physical step did not converge")
    t = (rhs[:, 1] + h*s)/(1+2*h)
    return np.column_stack((s, t))


OU_KILL_STRENGTH = .2
# Double-well amplitudes fitted to a 0.29 right/left QSD mass ratio on an
# 88x88 reflecting grid. Interpolate positive amplitudes in log space.
_DW_A = [.2, .25, .4, .65, 1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5.]
_DW_AMPLITUDE = [.26000, .27395, .28949, .27451, .22757, .15934, .10628,
                 .068827, .043588, .027093, .016572, .0099974, .0059605]


def killing_rate(q, case, a):
    s = np.asarray(q)[:, 0]
    if case == "ou":
        return OU_KILL_STRENGTH * (s + 1.)**2
    if case == "doublewell":
        amplitude = np.exp(np.interp(a, _DW_A, np.log(_DW_AMPLITUDE)))
        return amplitude * (1. + np.tanh(s / 2.))
    raise ValueError(case)


def killed_ou(a):
    """Gaussian forward ground state in intrinsic coordinates."""
    omega = np.sqrt(a*a + 4*D*OU_KILL_STRENGTH)
    var = 2*D/(a + omega)
    mean = -2*OU_KILL_STRENGTH*var/omega
    principal = OU_KILL_STRENGTH*((mean+1)**2 + var)
    return mean, var, principal, omega
