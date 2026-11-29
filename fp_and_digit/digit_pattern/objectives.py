"""Standard MeanFlow regression on independent observed-target / noise pairs."""
import torch


def sample_times(count, generator, device, diagonal_probability=0.75,
                 distribution="logit_normal", endpoint_fraction=0.0):
    if not 0 <= diagonal_probability <= 1:
        raise ValueError("diagonal_probability must be in [0,1].")
    if distribution not in {"logit_normal", "uniform"} or not 0 <= endpoint_fraction <= 1:
        raise ValueError("Invalid time distribution or endpoint fraction.")
    if distribution == "uniform":
        times = torch.rand(count, 2, device=device, generator=generator)
    else:
        times = (torch.randn(count, 2, device=device, generator=generator) - 0.4).sigmoid()
    r, t = times.min(-1, keepdim=True).values, times.max(-1, keepdim=True).values
    diagonal = torch.rand(count, 1, device=device, generator=generator) < diagonal_probability
    # Uniform diagonal times give direct coverage near the thin target strokes.
    diagonal_t = times[:, :1] if distribution == "uniform" else t
    r, t = torch.where(diagonal, diagonal_t, r), torch.where(diagonal, diagonal_t, t)
    if endpoint_fraction:
        endpoint = (~diagonal) & (torch.rand(count, 1, device=device, generator=generator) < endpoint_fraction)
        r, t = torch.where(endpoint, 0.0, r), torch.where(endpoint, 1.0, t)
    return r, t


def meanflow_loss(model, source, target, condition, generator,
                  diagonal_probability=0.75, adaptive_power=0.0, r=None, t=None,
                  time_distribution="logit_normal", endpoint_fraction=0.0):
    """Paper Eq. 11. Target particles are observations, never model endpoints.

    JVP tangents are (source-target, 0, 1), with condition held fixed.
    The target including its JVP is stopped. adaptive_power=0 gives plain MSE.
    """
    if source.ndim != 2 or source.shape != target.shape or source.shape[-1] != 2:
        raise ValueError("source and target must have identical [N,2] shapes.")
    if not 0 <= adaptive_power <= 1:
        raise ValueError("adaptive_power must be in [0,1].")
    if (r is None) != (t is None):
        raise ValueError("Supply both r and t, or neither.")
    if r is None:
        r, t = sample_times(len(source), generator, source.device, diagonal_probability,
                            time_distribution, endpoint_fraction)
    e, x = source.detach(), target.detach()
    z, v = (1 - t) * x + t * e, e - x
    with torch.no_grad():
        _, derivative = torch.func.jvp(lambda z_, r_, t_: model(z_, r_, t_, condition),
                                      (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        regression_target = v - (t - r) * derivative
    error = model(z, r, t, condition) - regression_target
    squared_norm = error.square().sum(dim=-1)
    weight = (squared_norm.detach() + 1e-3).pow(-adaptive_power)
    loss = (weight * squared_norm).mean()
    same = (r == t).squeeze(-1)
    details = {"raw_mse": error.square().mean().detach(),
               "diagonal_fraction": same.float().mean(),
               "diagonal_mse": error[same].square().mean().detach() if same.any() else error.new_tensor(float('nan')),
               "off_diagonal_mse": error[~same].square().mean().detach() if (~same).any() else error.new_tensor(float('nan'))}
    return loss, details
