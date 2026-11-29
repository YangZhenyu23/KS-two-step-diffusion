"""Predeclared convergence and independent physical-time checks."""
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from .common import key, rng_for, write_json
from .data import load_truth
from .evaluation import clouds_timed, stage_models
from .physics import (to_x, to_q, sample_equilibrium, physical_step, equilibrium_density_q,
                      potential_q, D)
from .spectral import estimate_spectrum, evaluate_modes
from .metrics import histogram_w2, common_halfwidth


def physical_relaxation(cfg, a, truth_gap):
    initial = to_q(sample_equilibrium(cfg.case, a, cfg.physical_n,
                  rng_for(cfg.seed, "physical_initial", cfg.case, a)))
    if cfg.case == "ou":
        perturbation = np.tanh(initial[:, 0]/np.sqrt(D/a))
        observable = lambda q: q[:, 0]
    else:
        perturbation = np.sign(initial[:, 0])
        observable = lambda q: np.sign(q[:, 0])
    # g is bounded and empirically centered, so pi*(1+0.2*g) is a positive
    # normalized perturbation. Its linear response is E[g(X0) observable(Xt)].
    perturbation -= perturbation.mean()
    baseline = np.mean(perturbation*observable(initial))
    horizon = cfg.physical_horizon_rates/truth_gap
    results = []
    for ratio in (1, 2, 4):
        requested_dt = cfg.physical_dt/ratio
        steps = int(np.ceil(horizon/requested_dt))
        dt = horizon/steps
        sample_steps = np.unique(np.linspace(0, steps, 121).round().astype(int))
        points, q = [], initial.copy()
        rng = rng_for(cfg.seed, "physical_noise", cfg.case, a, ratio)
        record = 0
        for step in range(steps+1):
            if record < len(sample_steps) and step == sample_steps[record]:
                response = perturbation*observable(q)/baseline
                points.append((step*dt, float(response.mean()),
                               float(response.std(ddof=1)/np.sqrt(len(response)))))
                record += 1
            if step < steps:
                q = physical_step(q, a, dt, rng, cfg.case)
        points = np.asarray(points)
        valid = (points[:, 0] >= .5/truth_gap)&(points[:, 1] > 2*points[:, 2])
        fit_rate = None
        if valid.sum() >= 5:
            slope = np.polyfit(points[valid, 0], np.log(points[valid, 1]), 1,
                               w=points[valid, 1]/np.maximum(points[valid, 2], 1e-8))[0]
            fit_rate = float(-slope)
        results.append(dict(a=a, dt=dt, requested_dt=requested_dt, n=len(initial), steps=steps,
            time=points[:, 0], response=points[:, 1], standard_error=points[:, 2],
            truth_decay=np.exp(-truth_gap*points[:, 0]), truth_gap=truth_gap, fitted_late_rate=fit_rate,
            fit_points=int(valid.sum()), interpretation="secondary noisy response; not an independent truth certificate",
            scheme="exact_OU" if cfg.case == "ou" else "drift_implicit_Euler"))
    return results


def run_diagnostics(cfg, out, mf, dp, device):
    root = Path(out)/"diagnostics"
    root.mkdir(exist_ok=True)
    convergence, basis, bins, relaxation, modes_info, potential_info = [], [], [], [], [], []
    arrays = {}
    stages, selected_key = stage_models(cfg, out, mf, device)
    for a in cfg.representatives:
        truth = load_truth(out, a)
        nmax = max(cfg.convergence_n)
        source = rng_for(cfg.seed, "convergence_source", cfg.case, a).normal(size=(nmax, 2))
        ref = sample_equilibrium(cfg.case, a, nmax, rng_for(cfg.seed, "convergence_reference", cfg.case, a))
        ref2 = sample_equilibrium(cfg.case, a, nmax, rng_for(cfg.seed, "convergence_self", cfg.case, a))
        generated, _ = clouds_timed(stages, selected_key, dp, source, a, device)
        clouds = {"reference": ref, **generated}
        halfwidth = common_halfwidth([ref, ref2, *generated.values()], cfg.hist_halfwidth)
        for n in cfg.convergence_n:
            for method, x in clouds.items():
                sp = estimate_spectrum(x[:n], cfg.case, cfg.basis_grid, cfg.basis_width, cfg.basis_cutoff)
                target = ref2[:n] if method == "reference" else ref[:n]
                convergence.append(dict(a=a, n=n, method=method, gap=sp["rates"][0],
                    relative_error=abs(sp["rates"][0]/truth["rates"][0]-1),
                    w2=histogram_w2(x[:n], target, cfg.hist_bins, halfwidth),
                    truth_gap=truth["rates"][0], halfwidth=halfwidth, rank=sp["rank"]))
        n_basis = min(cfg.eval_n, nmax)
        if cfg.case == "doublewell":
            grids = [7, 9, 11] if cfg.profile != "smoke" else [3, 5, 7]
            for grid in grids:
                for width in [.5, .75, 1.]:
                    sp = estimate_spectrum(ref[:n_basis], cfg.case, grid, width, cfg.basis_cutoff)
                    basis.append(dict(a=a, grid=grid, width=width, n=n_basis,
                        gap=sp["rates"][0], truth_gap=truth["rates"][0], rank=sp["rank"],
                        chosen=(grid == cfg.basis_grid and width == cfg.basis_width)))
        for b in ([64, 96, 128] if cfg.profile == "full" else [12, 24, 32]):
            for method, x in clouds.items():
                target = ref2[:n_basis] if method == "reference" else ref[:n_basis]
                bins.append(dict(a=a, bins=b, n=n_basis, method=method, halfwidth=halfwidth,
                                  w2=histogram_w2(x[:n_basis], target, b, halfwidth)))
        relaxation.extend(physical_relaxation(cfg, a, truth["rates"][0]))
        # Mode display uses intrinsic q axes; all networks still operate in x-y.
        qs = np.linspace(-2.5, 2.5, 101)
        qx, qy = np.meshgrid(qs, qs, indexing="ij")
        qpoints = np.column_stack((qx.ravel(), qy.ravel()))
        xpoints = to_x(qpoints)
        density = equilibrium_density_q(qpoints, a, cfg.case)
        if cfg.case == "ou":
            true_mode = qpoints[:, 0]/np.sqrt(D/a)
        else:
            interp = RegularGridInterpolator((truth["qx"], truth["qy"]), truth["modes"][:, :, 0],
                                               bounds_error=False, fill_value=np.nan)
            true_mode = interp(qpoints)
        weights = density/np.sum(density)
        finite = np.isfinite(true_mode)
        true_mode -= np.sum(weights[finite]*true_mode[finite])/weights[finite].sum()
        true_mode /= np.sqrt(np.sum(weights[finite]*true_mode[finite]**2))
        prefix = key(a)
        arrays[prefix+"_truth_mode"] = true_mode.reshape(qx.shape)
        arrays[prefix+"_density"] = density.reshape(qx.shape)
        arrays[prefix+"_potential"] = potential_q(qpoints, a, cfg.case).reshape(qx.shape)
        arrays[prefix+"_particles_q"] = to_q(ref[:min(n_basis, 5000)])
        arrays["q_axis"] = qs
        for method, x in clouds.items():
            sp = estimate_spectrum(x[:n_basis], cfg.case, cfg.basis_grid, cfg.basis_width, cfg.basis_cutoff)
            mode = evaluate_modes(xpoints, sp, cfg.case)[:, 0]
            mode -= np.sum(weights*mode)
            mode /= np.sqrt(np.sum(weights*mode**2))
            if np.sum(weights[finite]*mode[finite]*true_mode[finite]) < 0:
                mode *= -1
            arrays[prefix+"_"+method+"_mode"] = mode.reshape(qx.shape)
            modes_info.append(dict(a=a, method=method, gap=sp["rates"][0],
                                   normalization="common equilibrium-weighted display norm; sign aligned to truth"))
        potential_info.append(dict(a=a, coordinates="intrinsic q; rotate by pi/4 for physical x-y",
                                   source="known potential, independent equilibrium sampler"))
    write_json(root/"convergence.json", convergence)
    write_json(root/"basis_sensitivity.json", basis)
    write_json(root/"bin_sensitivity.json", bins)
    write_json(root/"physical_relaxation.json", relaxation)
    write_json(root/"modes.json", modes_info)
    write_json(root/"potential_panels.json", potential_info)
    np.savez_compressed(root/"figure_arrays.npz", **arrays)
