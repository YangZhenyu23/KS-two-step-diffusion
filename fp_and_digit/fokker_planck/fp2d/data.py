import json
from functools import partial
from pathlib import Path
import numpy as np
from .common import key, rng_for, write_json, Timer
from .physics import sample_equilibrium, marginal_table
from .qsd import target_for
from .spectral import truth_reference, ensemble_rate


def data_tasks(cfg):
    # Reference sets are generated before training but never used in optimization
    # or checkpoint selection. Their seed namespaces are independent.
    return [(split, a) for split, a in cfg.conditions()]


def prepare_data(cfg, out, bar):
    root = Path(out)/"data"
    root.mkdir(exist_ok=True)
    summary = []
    for split, a in data_tasks(cfg):
        stem = root/f"{split}_{key(a)}"
        manifest_path = Path(str(stem)+".json")
        if manifest_path.exists():
            meta = json.loads(manifest_path.read_text())
            summary.append(meta)
            bar.update(1)
            continue
        bar.set_postfix(case=cfg.case, a=f"{a:.3g}", task=split)
        if cfg.kill:
            target = target_for(cfg, a)
            sample, sampler = target.sample, target.sampler
        else:
            sample = partial(sample_equilibrium, cfg.case, a)
            sampler = "analytic_gaussian" if cfg.case == "ou" else marginal_table(a)[2]
        with Timer() as elapsed:
            cloud = {}
            if split == "train":
                cloud["target"] = sample(cfg.train_n,
                    rng_for(cfg.seed, "training_target", cfg.case, a)).astype(np.float32)
            if split == "validation":
                cloud["target"] = sample(cfg.validation_n,
                    rng_for(cfg.seed, "validation_target", cfg.case, a)).astype(np.float32)
                cloud["source"] = rng_for(cfg.seed, "validation_source", cfg.case, a).normal(
                    size=(cfg.validation_n, 2)).astype(np.float32)
            else:
                for r in range(cfg.replicates):
                    cloud[f"reference_{r}"] = sample(cfg.eval_n,
                        rng_for(cfg.seed, "final_reference", cfg.case, a, r))
                    cloud[f"self_reference_{r}"] = sample(cfg.eval_n,
                        rng_for(cfg.seed, "final_self_reference", cfg.case, a, r))
            np.savez_compressed(Path(str(stem)+".npz"), **cloud)
        bar.set_postfix(case=cfg.case, a=f"{a:.3g}", task="truth")
        truth = truth_reference(cfg.case, a, cfg)
        if cfg.require_truth_convergence and not truth["converged"]:
            raise RuntimeError(f"Truth solver did not converge at a={a}. Increase mesh_sizes/box "
                               "via --config. No neural training has started.")
        truth_arrays = {k: v for k, v in truth.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(root/f"truth_{key(a)}.npz", **truth_arrays)
        truth_json = {k: v for k, v in truth.items() if k not in {"modes", "cell_mass", "qx", "qy"}}
        write_json(root/f"truth_{key(a)}.json", truth_json)
        meta = dict(split=split, a=a, generation_seconds=elapsed.seconds,
                    shapes={k: list(v.shape) for k, v in cloud.items()},
                    sampler=sampler,
                    truth_converged=truth["converged"])
        # The correctness gate uses separate validation reference clouds only.
        # Test spectra never determine settings or whether a model checkpoint wins.
        if split == "validation":
            gate_cloud = sample(max(cfg.eval_n, cfg.validation_n),
                rng_for(cfg.seed, "spectral_gate", cfg.case, a))
            rate = ensemble_rate(gate_cloud, cfg, a)
            rate_error = abs(rate / truth["rates"][0] - 1)
            meta["spectral_gate"] = dict(relative_error=rate_error, rate=rate,
                                          n=len(gate_cloud), passed=rate_error <= (.02 if cfg.case == "ou" else .05))
            if cfg.profile == "full" and not meta["spectral_gate"]["passed"]:
                raise RuntimeError(f"Reference-cloud spectral gate failed at validation a={a}: "
                                   f"rate error {rate_error:.2%}. Check basis/sample convergence first.")
        write_json(manifest_path, meta)
        summary.append(meta)
        bar.update(1)
    write_json(root/"manifest.json", summary)
    return summary


def load_cloud(out, split, a):
    with np.load(Path(out)/"data"/f"{split}_{key(a)}.npz") as f:
        return {k: f[k] for k in f.files}


def load_truth(out, a):
    root = Path(out)/"data"
    truth = json.loads((root/f"truth_{key(a)}.json").read_text())
    with np.load(root/f"truth_{key(a)}.npz") as f:
        truth.update({k: f[k] for k in f.files})
    return truth
