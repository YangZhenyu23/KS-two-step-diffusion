"""Chunked exact OT pairing and log-domain particle Sinkhorn divergence.

Convention: C_ij=||x_i-y_j||^2, OT_eps=<P,C>+eps*KL(P || a tensor b),
where generalized KL includes -sum(P)+1. Uniform empirical masses are used.
The envelope gradient treats the converged optimal coupling as constant.
No empirical sampling floor is subtracted from any metric.
"""
import math
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .common import rng_for


def paired_cloud(target, seed, case, a, refresh_index, chunk=512):
    rng = rng_for(seed, "pairing", case, float(a), int(refresh_index))
    source = rng.normal(size=target.shape)
    shuffled = target[rng.permutation(len(target))]
    paired = np.empty_like(shuffled)
    for i in range(0, len(target), chunk):
        x, y = source[i:i+chunk], shuffled[i:i+chunk]
        rows, cols = linear_sum_assignment(cdist(x, y, "sqeuclidean"))
        paired[i+rows] = y[cols]
    return source.astype(np.float32), paired.astype(np.float32)


@torch.no_grad()
def sinkhorn_plan(x, y, epsilon=.01, tolerance=1e-5, initial_iters=100, max_iters=6400):
    # Float64 dual iterations: the neural network itself remains float32.
    x, y = x.double(), y.double()
    # Build squared Euclidean cost one coordinate at a time, without an (n,m,d) tensor.
    C = (x[:, None, 0] - y[None, :, 0]).square_()
    for axis in range(1, x.shape[1]):
        delta = x[:, None, axis] - y[None, :, axis]
        C.add_(delta.square_())
        del delta
    n, m = C.shape
    loga, logb = -math.log(n), -math.log(m)
    f, g = C.new_zeros(n), C.new_zeros(m)
    warmup = 0
    # Epsilon continuation is a warm start only. Convergence is checked at the
    # requested epsilon, and the final objective is always evaluated there.
    for factor in (16., 8., 4., 2.):
        eps = epsilon*factor
        for _ in range(20):
            f = eps*(loga-torch.logsumexp((g[None, :]-C)/eps, dim=1))
            g = eps*(logb-torch.logsumexp((f[:, None]-C)/eps, dim=0))
        warmup += 20
    eps, count, limit, extensions = epsilon, 0, initial_iters, 0
    residual = float("inf")
    accelerations = 0
    while count < max_iters:
        for _ in range(min(limit-count, max_iters-count)):
            f = eps*(loga-torch.logsumexp((g[None, :]-C)/eps, dim=1))
            g = eps*(logb-torch.logsumexp((f[:, None]-C)/eps, dim=0))
            count += 1
            if count % 20 == 0 or count == limit:
                logP = (f[:, None]+g[None, :]-C)/eps
                rows = torch.exp(torch.logsumexp(logP, dim=1))
                cols = torch.exp(torch.logsumexp(logP, dim=0))
                residual = max(float((rows-1/n).abs().sum()), float((cols-1/m).abs().sum()))
                if residual <= tolerance:
                    P = torch.exp(logP)
                    objective = (P*C).sum()+eps*(P*(logP-loga-logb)-P).sum()+eps
                    return P, objective, dict(iterations=count, warmup_iterations=warmup,
                                              marginal_l1=residual, extensions=extensions,
                                              dual_accelerations=accelerations)
        extensions += 1
        # Nearly discrete matchings can make plain matrix scaling very slow.
        # Optimize the smooth semi-dual with L-BFGS, then recheck the actual
        # marginals with the same tolerance. This changes neither cost nor eps.
        dual = g.clone()
        opt = torch.optim.LBFGS([dual], lr=1., max_iter=200, max_eval=300,
                               tolerance_grad=tolerance/(10*m), tolerance_change=1e-14,
                               history_size=20, line_search_fn="strong_wolfe")
        # LBFGS enables autograd inside its closure. The semi-dual gradient is
        # analytic, so accumulating a graph on dual.grad would retain dense tensors.
        @torch.no_grad()
        def closure():
            local_f = eps*(loga-torch.logsumexp((dual[None, :]-C)/eps, dim=1))
            local_p = torch.exp((local_f[:, None]+dual[None, :]-C)/eps)
            dual.grad = local_p.sum(dim=0)-1/m
            return -local_f.mean()-dual.mean()
        opt.step(closure)
        g = dual.detach()
        f = eps*(loga-torch.logsumexp((g[None, :]-C)/eps, dim=1))
        accelerations += 1
        logP = (f[:, None]+g[None, :]-C)/eps
        P = torch.exp(logP)
        residual = max(float((P.sum(1)-1/n).abs().sum()), float((P.sum(0)-1/m).abs().sum()))
        if residual <= tolerance:
            objective = (P*C).sum()+eps*(P*(logP-loga-logb)-P).sum()+eps
            return P, objective, dict(iterations=count, warmup_iterations=warmup,
                                      marginal_l1=residual, extensions=extensions,
                                      dual_accelerations=accelerations)
        limit = min(max_iters, 2*limit)
    raise RuntimeError(f"Sinkhorn did not converge: L1 marginal error={residual:.3g}, "
                       f"tol={tolerance}, iterations={count}. Increase sinkhorn_max_iters; "
                       "no gradient update was performed for this solve.")


class _EntropicOT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, epsilon, tolerance, initial_iters, max_iters, stats):
        P, value, info = sinkhorn_plan(x, y, epsilon, tolerance, initial_iters, max_iters)
        # Contract the plan now, while this solve owns it. Backward only needs
        # point-wise gradients, even when both arguments refer to the same cloud.
        gx = gy = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            xd, yd = x.double(), y.double()
            if ctx.needs_input_grad[0]:
                gx = (2 * (P.sum(1)[:, None] * xd - P @ yd)).to(x.dtype)
            if ctx.needs_input_grad[1]:
                gy = (2 * (P.sum(0)[:, None] * yd - P.T @ xd)).to(y.dtype)
        ctx.save_for_backward(gx, gy)
        stats.append(info)
        return value.to(x.dtype)

    @staticmethod
    def backward(ctx, incoming):
        gx, gy = ctx.saved_tensors
        return (None if gx is None else incoming * gx,
                None if gy is None else incoming * gy, None, None, None, None, None)


def sinkhorn_divergence(x, y, cfg):
    stats = []
    def ot(u, v):
        return _EntropicOT.apply(u, v, cfg.sinkhorn_epsilon, cfg.sinkhorn_tolerance,
                                 cfg.sinkhorn_initial_iters, cfg.sinkhorn_max_iters, stats)
    value = ot(x, y)-.5*ot(x, x)-.5*ot(y, y)
    return value, dict(sinkhorn_iterations=max(s["iterations"] for s in stats),
                       sinkhorn_residual=max(s["marginal_l1"] for s in stats),
                       sinkhorn_extensions=sum(s["extensions"] for s in stats),
                       sinkhorn_dual_accelerations=sum(s["dual_accelerations"] for s in stats))


def exact_particle_loss(x, y):
    if len(x) != len(y):
        raise ValueError("Assignment objective needs equal batch counts")
    rows, cols = linear_sum_assignment(cdist(x.detach().cpu().double().numpy(),
                                             y.detach().cpu().double().numpy(), "sqeuclidean"))
    return (x[rows]-y[cols]).square().sum(dim=1).mean()
