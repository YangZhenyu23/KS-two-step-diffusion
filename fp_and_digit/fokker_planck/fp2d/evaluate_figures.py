"""Generate the four final figures from a completed run.

    python -m fp2d.evaluate_figures --case doublewell --kill --seed 0 --out runs
"""
import argparse
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from fp2d.common import key, rng_for
from fp2d.config import Config
from fp2d.plots import METHODS, plot_metrics, plot_particles, plt


def load_generators(cfg, run, requested_device):
    import torch
    from fp2d.evaluation import correct_cloud, stage_models
    from fp2d.models import generate, make_models
    from fp2d.training import load_checkpoint

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if requested_device == "auto" else requested_device)
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True)
    mf, dp = make_models(cfg, device)
    for model, filename in ((mf, "mf_selected.pt"), (dp, "dp_selected.pt")):
        model.load_state_dict(load_checkpoint(run / "checkpoints" / filename)["state"])
    stages, selected = stage_models(cfg, run, mf, device)

    def predict(source, a):
        result = {name: generate(model, None, source, a, device)[0]
                  for name, model in stages.items()}
        result["dp"] = correct_cloud(dp, result[selected], a, device)
        return {"mf": result["mf"], "dp": result["dp"]}

    return predict


def read_clouds(path, names, n):
    with np.load(path, allow_pickle=False) as archive:
        clouds = {name: archive[name] for name in names}
    for name, x in clouds.items():
        if x.shape != (n, 2) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {name} cloud in {path}")
    return clouds


def get_clouds(cfg, run, split, a, r, names, predictors):
    stem = f"{split}_{key(a)}"
    path = run / "evaluation" / f"{stem}_rep{r}.npz"
    if path.is_file():
        try:
            return read_clouds(path, names, cfg.eval_n), path
        except (KeyError, ValueError, BadZipFile, EOFError) as exc:
            tqdm.write(f"Rebuilding incomplete archive {path.name} ({exc})")

    source = rng_for(cfg.seed, "final_source", cfg.case, a, r).normal(size=(cfg.eval_n, 2))
    clouds = dict(source=source, **predictors()(source, a))
    with np.load(run / "data" / f"{stem}.npz", allow_pickle=False) as data:
        clouds["reference"] = data[f"reference_{r}"]
        if "self_reference" in names:
            clouds["self_reference"] = data[f"self_reference_{r}"]
    for name in names:
        x = clouds[name]
        if x.shape != (cfg.eval_n, 2) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {name} cloud for {stem}, replicate {r}")
    return clouds, None


def cached_summary(cfg, run):
    path = run / "evaluation" / "summary.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    rows = [row for row in rows if row["method"] in METHODS]
    if not cfg.kill:
        for row in rows:
            if "rate_mean" not in row and "gap_mean" in row:
                row["rate_mean"] = row["gap_mean"]
                row["rate_sampling_sd"] = row["gap_sampling_sd"]
    expected = {(s, a, m) for s, a in cfg.conditions(False) for m in METHODS}
    found = {(row["split"], row["a"], row["method"]) for row in rows}
    if found != expected or len(rows) != len(expected):
        return None
    for row in rows:
        if row["replicates"] != cfg.replicates:
            return None
        for metric in ("w2", "rate"):
            mean = row.get(metric + "_mean")
            if mean is None or not np.isfinite(mean):
                return None
            sd = row[metric + "_sampling_sd"]
            if cfg.replicates > 1 and (sd is None or not np.isfinite(sd)):
                return None
    return rows


def display_maps(clouds, columns, limit):
    edges = np.linspace(-limit, limit, 65)
    area = (edges[1] - edges[0]) ** 2
    maps = {}
    for name in columns:
        x = clouds[name]
        counts = np.histogram2d(x[:, 0], x[:, 1], bins=(edges, edges))[0]
        maps[name] = (counts.T / (len(x) * area), 1 - counts.sum() / len(x))
    return maps


def metric_summary(cfg, archives, halfwidth):
    from fp2d.metrics import histogram_w2
    from fp2d.spectral import ensemble_rate

    rows = []
    method_names = METHODS
    total = len(method_names) * sum(len(paths) for paths in archives.values())
    with tqdm(total=total, desc="Computing W2 and decay rate", unit="pair") as progress:
        for split, a in cfg.conditions(False):
            values = {m: [] for m in method_names}
            for r, path in enumerate(archives[split, a]):
                with np.load(path, allow_pickle=False) as archive:
                    ref = archive["reference"]
                    for name in values:
                        progress.set_postfix_str(f"{split} a={a:.5g} rep={r} {name}")
                        x = ref if name == "reference" else archive[name]
                        target = archive["self_reference"] if name == "reference" else ref
                        w2 = histogram_w2(x, target, cfg.hist_bins, halfwidth)
                        values[name].append((w2, ensemble_rate(x, cfg, a)))
                        progress.update()
            for name, pairs in values.items():
                row = dict(split=split, a=a, method=name, replicates=len(pairs))
                for metric, samples in zip(("w2", "rate"), zip(*pairs)):
                    row[metric + "_mean"] = float(np.mean(samples))
                    row[metric + "_sampling_sd"] = float(np.std(samples, ddof=1)) if len(samples) > 1 else None
                rows.append(row)
    return rows


def collect(cfg, run, device, temp):
    summary = cached_summary(cfg, run)
    columns = ["source", *METHODS]
    names = columns if summary is not None else [*columns, "self_reference"]
    maps, archives = {}, {}
    halfwidth = cfg.hist_halfwidth
    limit = 3.0 if cfg.case == "doublewell" else 2.5

    @cache
    def predictors():
        return load_generators(cfg, run, device)

    if summary is not None:
        print("  Using saved evaluation summary and replicate 0 for particle panels.", flush=True)
    else:
        from fp2d.metrics import common_halfwidth
        print("  Preparing evaluation clouds for a common histogram domain.", flush=True)
    conditions = cfg.conditions(False)
    replicates = 1 if summary is not None else cfg.replicates
    with tqdm(total=len(conditions) * replicates, desc="Preparing clouds", unit="rep") as progress:
        for split, a in conditions:
            archives[split, a] = []
            for r in range(replicates):
                progress.set_postfix_str(f"{split} a={a:.5g} rep={r}")
                clouds, path = get_clouds(cfg, run, split, a, r, names, predictors)
                if r == 0:
                    maps[split, a] = display_maps(clouds, columns, limit)
                if summary is None:
                    comparison = {k: x for k, x in clouds.items() if k != "source"}
                    halfwidth = max(halfwidth, common_halfwidth(comparison.values(), cfg.hist_halfwidth))
                    if path is None:
                        path = temp / f"{split}_{key(a)}_rep{r}.npz"
                        np.savez(path, **comparison)
                    archives[split, a].append(path)
                progress.update()
    if summary is None:
        summary = metric_summary(cfg, archives, halfwidth)
    return summary, maps, limit


def evaluate_figures(cfg, run, device):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    with threadpool_limits(limits=cfg.threads), TemporaryDirectory(prefix="fp2d-figures-") as temp:
        rows, panels, limit = collect(cfg, run, device, Path(temp))
    figdir = run / "figures"
    figdir.mkdir(exist_ok=True)
    plot_metrics(cfg, rows, run, figdir)
    plot_particles(cfg, panels, limit, figdir)
    print(f"Saved four figures in {figdir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("runs"), help="Original training output root")
    parser.add_argument("--case", choices=("doublewell", "ou"), default="doublewell")
    parser.add_argument("--kill", action="store_true", help="Read killed FP runs")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", type=int, nargs="+", help="Default: all saved seeds for the case")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N for missing predictions")
    args = parser.parse_args()
    case_dir = (args.out / "killed" if args.kill else args.out) / args.case
    selected = [args.seed] if args.seed is not None else args.seeds
    if selected is None:
        selected = sorted(int(p.name[5:]) for p in case_dir.glob("seed_*")
                          if p.name[5:].isdigit() and (p / "config.json").is_file())
    if not selected:
        parser.error(f"No saved runs found in {case_dir}")
    for seed in dict.fromkeys(selected):
        run = case_dir / f"seed_{seed}"
        if not (run / "config.json").is_file():
            parser.error(f"Missing run configuration: {run / 'config.json'}")
        cfg = Config(**json.loads((run / "config.json").read_text()))
        cfg.validate()
        if (cfg.case, cfg.seed, cfg.kill) != (args.case, seed, args.kill):
            parser.error(f"Case or seed mismatch in {run / 'config.json'}")
        print(f"Evaluating {cfg.case}, seed {seed}", flush=True)
        evaluate_figures(cfg, run, args.device)


if __name__ == "__main__":
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
