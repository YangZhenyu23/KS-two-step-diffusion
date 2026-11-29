"""Independent finite-volume truth and final-ensemble Dirichlet estimates."""
import time
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.special import exprel
from .physics import D, ROTATION, to_q, potential_q, omitted_mass, killing_rate, killed_ou


def grid_operator(a, n, box, case, kill=False):
    """Positive backward finite-volume operator and its symmetric form."""
    if np.isscalar(n):
        n = (int(n), int(n))
    nx, ny = n
    h = 2*np.array(box)/np.array(n)
    axes = [-b + (np.arange(k)+.5)*d for b, k, d in zip(box, n, h)]
    xx, yy = np.meshgrid(*axes, indexing="ij")
    q = np.column_stack((xx.ravel(), yy.ravel()))
    v = potential_q(q, a, case)/D
    ids = np.arange(nx*ny).reshape(nx, ny)
    diag = killing_rate(q, case, a) if kill else np.zeros(len(q))
    row, col, jumps, sym = [], [], [], []
    for i, j, d in [(ids[:-1].ravel(), ids[1:].ravel(), h[0]),
                    (ids[:, :-1].ravel(), ids[:, 1:].ravel(), h[1])]:
        z = v[j]-v[i]
        fwd, rev = (D/d**2)/exprel(z), (D/d**2)/exprel(-z)
        np.add.at(diag, i, fwd)
        np.add.at(diag, j, rev)
        off = -np.sqrt(fwd*rev)
        row.extend([i, j])
        col.extend([j, i])
        jumps.extend([-fwd, -rev])
        sym.extend([off, off])
    row.append(ids.ravel())
    col.append(ids.ravel())
    ij = (np.concatenate(row), np.concatenate(col))
    def matrix(edges):
        return sparse.coo_matrix((np.concatenate(edges+[diag]), ij),
                                 shape=(len(q),len(q))).tocsr()
    return axes, matrix(jumps), matrix(sym), v


def fv_eigensystem(a, n, box=(3., 4.), case="doublewell", modes=3, kill=False):
    """Reflecting, reversible Scharfetter--Gummel finite-volume discretization.

    Jump i->j: (D/h^2) B((V_j-V_i)/D), B(z)=z/(exp(z)-1).
    Detailed balance holds with cell weights proportional to exp(-V_i/D).
    H=-diag(sqrt(pi))*L*diag(1/sqrt(pi)) is symmetric. Off-diagonal
    H_ij=-sqrt(rate_ij*rate_ji); no division by tiny tail probabilities.
    """
    started = time.perf_counter()
    (qx, qy), _, H, v = grid_operator(a, n, box, case, kill)
    nx, ny = len(qx), len(qy)
    v0 = np.random.default_rng(17).normal(size=len(v))
    if kill:
        rates = np.sort(eigsh(H, k=modes, sigma=0., which="LM", tol=1e-10,
                              return_eigenvectors=False, v0=v0))
        if np.any(rates <= 0) or not np.isfinite(rates).all():
            raise RuntimeError(f"Invalid killed spectrum {rates}")
        return dict(rates=rates, signed_eigenvalues=-rates, n=[nx, ny], box=list(box),
                    omitted_mass=omitted_mass(a, box, case), seconds=time.perf_counter()-started)
    pi = np.exp(-(v-v.min()))
    pi /= pi.sum()
    # Deterministic start; nonzero even/odd components avoid symmetry locking.
    rates, vectors = eigsh(H, k=modes+1, sigma=-1e-7, which="LM", tol=1e-9, v0=v0)
    order = np.argsort(rates)
    rates, vectors = rates[order], vectors[:, order]
    residuals = np.linalg.norm(H@vectors-vectors*rates, axis=0)
    if abs(rates[0]) > 1e-6 or rates[1] <= 0 or np.max(residuals) > 1e-5:
        raise RuntimeError(f"Invalid finite-volume spectrum: {rates}, residuals={residuals}")
    # Backward eigenfunctions normalized in cell-mass L2(pi).
    f = vectors[:, 1:]/np.sqrt(np.maximum(pi, np.finfo(float).tiny))[:, None]
    for k in range(modes):
        if np.sum(pi*f[:, k]*np.repeat(qx, ny)) < 0:
            f[:, k] *= -1
    return dict(rates=rates[1:], signed_eigenvalues=-rates[1:], zero_rate=float(rates[0]),
                residuals=residuals, qx=qx, qy=qy, modes=f.reshape(nx, ny, modes),
                cell_mass=pi.reshape(nx, ny), n=[nx, ny], box=list(box),
                omitted_mass=omitted_mass(a, box, case), seconds=time.perf_counter()-started)


def truth_reference(case, a, cfg):
    if case == "ou":
        if cfg.kill:
            _, _, principal, omega = killed_ou(a)
            increments = sorted(i*omega+j*4*a for i in range(3) for j in range(3))[:3]
            rates = principal + np.array(increments)
        else:
            rates = a * np.arange(1, 4)
        return dict(rates=rates, signed_eigenvalues=-rates,
                    converged=True, method="analytic", mesh_change=0., domain_change=0.,
                    history=[], seconds=0., omitted_mass=0.)
    started = time.perf_counter()
    history, previous, base = [], None, None
    mesh_change = np.inf
    for n in cfg.mesh_sizes:
        base = fv_eigensystem(a, n, cfg.truth_box, kill=cfg.kill)
        if previous is not None:
            mesh_change = abs(base["rates"][0]-previous["rates"][0])/base["rates"][0]
        history.append(dict(kind="mesh", n=base["n"], box=base["box"], rates=base["rates"],
                            seconds=base["seconds"], omitted_mass=base["omitted_mass"]))
        if previous is not None and mesh_change < cfg.mesh_tolerance:
            break
        previous = base
    # Keep precisely the same spacing when expanding the box; this isolates domain error.
    enlarged_n = [int(np.ceil(1.25*k)) for k in base["n"]]
    enlarged_box = (np.array(cfg.truth_box)*np.array(enlarged_n)/np.array(base["n"])).tolist()
    large = fv_eigensystem(a, enlarged_n, enlarged_box, kill=cfg.kill)
    domain_change = abs(large["rates"][0]-base["rates"][0])/large["rates"][0]
    history.append(dict(kind="domain", n=large["n"], box=large["box"], rates=large["rates"],
                        seconds=large["seconds"], omitted_mass=large["omitted_mass"]))
    converged = bool(mesh_change < cfg.mesh_tolerance and domain_change < cfg.domain_tolerance
                     and large["omitted_mass"] < 1e-8)
    # Retain the base-grid modes for display and base rates as the numerical reference.
    base.update(converged=converged, method="reversible_finite_volume", history=history,
                mesh_change=mesh_change, domain_change=domain_change,
                seconds=time.perf_counter()-started)
    return base


def features(x, case, grid=9, width=.75):
    q = to_q(x).astype(np.float64)
    s, t = q.T
    f, g = [], []
    for degree in range(1, 4):
        for j in range(degree+1):
            i = degree-j
            f.append(s**i*t**j)
            g.append(np.column_stack((i*s**(i-1)*t**j if i else np.zeros_like(s),
                                      j*s**i*t**(j-1) if j else np.zeros_like(s))))
    psi = np.column_stack(f)
    gradq = np.stack(g, axis=1)
    if case == "doublewell":
        xx, yy = np.meshgrid(np.linspace(-2.5, 2.5, grid), np.linspace(-2.5, 2.5, grid))
        centers = np.column_stack((xx.ravel(), yy.ravel()))
        delta = q[:, None, :]-centers[None, :, :]
        phi = np.exp(-np.sum(delta*delta, axis=2)/(2*width**2))
        psi = np.column_stack((psi, phi))
        gradq = np.concatenate((gradq, -phi[:, :, None]*delta/width**2), axis=1)
    return psi, gradq @ ROTATION.T


def estimate_spectrum(x, case, grid=9, width=.75, cutoff=1e-8, modes=3, chunk=4096):
    """Float64, centered feature covariance and known-D Dirichlet matrix.

    The stable parallel covariance merge avoids subtracting two huge moments.
    Gram whitening discards dependent directions, not small physical eigenvalues.
    """
    started = time.perf_counter()
    count, mean, covariance_sum, stiffness_sum = 0, None, None, None
    for start in range(0, len(x), chunk):
        f, grad = features(x[start:start+chunk], case, grid, width)
        m, local_mean = len(f), f.mean(axis=0)
        centered = f-local_mean
        gram = centered.T@centered
        stiffness = sum(grad[:, :, d].T@grad[:, :, d] for d in range(2))
        if count == 0:
            mean, covariance_sum, stiffness_sum = local_mean, gram, stiffness
        else:
            delta = local_mean-mean
            covariance_sum += gram + np.outer(delta, delta)*(count*m/(count+m))
            mean += delta*(m/(count+m))
            stiffness_sum += stiffness
        count += m
    if count < modes+2:
        raise ValueError("Too few particles for a spectral estimate")
    M, K = covariance_sum/count, D*stiffness_sum/count
    scale = np.sqrt(np.maximum(np.diag(M), 1e-30))
    active = np.diag(M) > max(float(np.diag(M).max())*1e-14, 1e-25)
    if active.sum() < modes:
        raise ValueError("Degenerate ensemble: insufficient feature variance")
    Ma = M[np.ix_(active, active)] / np.outer(scale[active], scale[active])
    Ka = K[np.ix_(active, active)] / np.outer(scale[active], scale[active])
    vals, vecs = eigh((Ma+Ma.T)/2)
    keep = vals > cutoff*vals[-1]
    W = vecs[:, keep]/np.sqrt(vals[keep])
    if keep.sum() < modes:
        raise ValueError("Insufficient Gram rank after whitening")
    H = W.T@Ka@W
    rates, coef = eigh((H+H.T)/2, subset_by_index=[0, modes-1])
    if np.any(rates <= 0) or not np.isfinite(rates).all():
        raise ValueError("Nonpositive spectral estimate; inspect Gram rank/basis")
    coefficients = np.zeros((len(mean), modes))
    coefficients[active] = (W@coef)/scale[active, None]
    return dict(rates=rates, signed_eigenvalues=-rates, relaxation_times=1/rates,
                mean=mean, coefficients=coefficients, rank=int(keep.sum()),
                gram_condition=float(vals[-1]/vals[keep][0]), original_features=len(mean),
                grid=grid, width=width, cutoff=cutoff, seconds=time.perf_counter()-started)


def evaluate_modes(x, spectral, case):
    f, _ = features(x, case, spectral["grid"], spectral["width"])
    return (f-spectral["mean"])@spectral["coefficients"]


def ensemble_rate(x, cfg, a):
    """Estimate the plotted decay rate from one final ensemble."""
    if cfg.kill:
        return float(killing_rate(to_q(x), cfg.case, a).mean())
    return estimate_spectrum(x, cfg.case, cfg.basis_grid, cfg.basis_width,
                             cfg.basis_cutoff, modes=1)["rates"][0]
