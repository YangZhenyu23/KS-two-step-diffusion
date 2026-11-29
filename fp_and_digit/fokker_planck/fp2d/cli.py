import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from threadpoolctl import threadpool_limits
from .common import Timer, seed_for, write_json
from .config import Config
from .data import prepare_data, data_tasks
from .models import make_models
from .training import train_meanflow, train_corrector
from .evaluate_figures import evaluate_figures


def parser():
    p = argparse.ArgumentParser(description="Complete native-2D FP experiment: data -> MeanFlow -> DeepParticle -> test/plots")
    p.add_argument("--case", choices=["ou", "doublewell", "both"], required=True)
    p.add_argument("--profile", choices=["full", "quick", "smoke"], default="full")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, default=None)
    group.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--config", type=Path, help="Optional JSON overrides; effective configuration is always saved")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--kill", action="store_true", help="Use the killed FP quasi-stationary target")
    p.add_argument("--noft", action="store_true", help="Skip optional MeanFlow distribution fine-tuning")
    p.add_argument("--resume", action="store_true", help="Continue compatible last checkpoints; completed stages are reused")
    p.add_argument("--no-diagnostics", action="store_true", help=argparse.SUPPRESS)
    return p


def metadata(cfg, device):
    project = Path(__file__).resolve().parents[1]
    files = sorted(project.glob("fp2d/*.py"))+[project/"run_experiment.py", project/"requirements.txt"]
    return dict(python=sys.version, platform=platform.platform(), device=str(device),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                package_versions={p: importlib.metadata.version(p) for p in
                                  ["torch", "numpy", "scipy", "POT", "matplotlib", "tqdm", "threadpoolctl"]},
                source_sha256={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                donor_revisions={"KS":"252530e490a95f89181087e8d95853ce479cc1c4",
                    "KPP_main":"48c9ff32a3b8e5bf0bc855dde9af55968a2134b3",
                    "KPP_alignment":"b82932fbe0bf265e23d7f6af3d6a564997fea932"},
                kill=cfg.kill, seed=cfg.seed, seed_algorithm="SHA256(JSON([seed, namespace...])) first 8 little-endian bytes mod (2^63-1)",
                source="N(0,I2); independent training, validation, testing namespaces",
                physical_state_dimension=2, conditioning="2*log10(a/0.25)/log10(16)-1; no clipping",
                fixed_physics={"D":.2,"theta":np.pi/4}, profile=cfg.profile)


def compatible_resume_sources(previous, current):
    if previous == current:
        return True
    # Each approved migration pins both complete source trees. A different
    # training script, partial patch or later change must still fail the guard.
    def fingerprint(hashes):
        portable = {path.replace("\\", "/"): digest for path, digest in hashes.items()}
        payload = json.dumps(portable, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    migrations = Path(__file__).resolve().parents[1] / "resume_compatibility.json"
    if not migrations.is_file():
        return False
    old_hash, new_hash = fingerprint(previous), fingerprint(current)
    return any(row["from"] == old_hash and row["to"] == new_hash
               for row in json.loads(migrations.read_text()))


def main(argv=None):
    args = parser().parse_args(argv)
    overrides = json.loads(args.config.read_text()) if args.config else {}
    protected = {"case", "profile", "seed", "device", "threads", "kill"}
    if protected.intersection(overrides):
        raise ValueError("Use CLI flags for case, profile, seed, device, threads and kill")
    cases = ["ou", "doublewell"] if args.case == "both" else [args.case]
    seeds = args.seeds or ([args.seed] if args.seed is not None else
                           ([0, 1, 2] if args.profile == "full" else [0]))
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Seeds must be distinct nonnegative integers")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("This implementation supports CPU and CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but this PyTorch installation has no available CUDA device")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    jobs = []
    for case in cases:
        for seed in seeds:
            cfg = Config.preset(args.profile, case=case, seed=seed, kill=args.kill, device=args.device, threads=args.threads)
            for k, value in overrides.items():
                if k not in cfg.to_dict():
                    raise ValueError(f"Unknown configuration field: {k}")
                setattr(cfg, k, value)
            if args.noft:
                cfg.ft_updates_per_a = 0
            cfg.validate()
            run_root = args.out.resolve()
            if cfg.kill:
                run_root = run_root / "killed"
            out = run_root / case / f"seed_{seed}"
            config_path = out/"config.json"
            if config_path.exists():
                if not args.resume:
                    raise FileExistsError(f"{out} already exists. Use --resume or a different --out.")
                old = json.loads(config_path.read_text())
                new = cfg.to_dict()
                ignored = {"device", "threads"}
                if {k:v for k,v in old.items() if k not in ignored} != {k:v for k,v in new.items() if k not in ignored}:
                    raise ValueError(f"Resume configuration differs from {config_path}; use the original configuration")
            elif out.exists() and any(out.iterdir()):
                raise FileExistsError(f"Refusing to mix a new run with existing files in {out}")
            out.mkdir(parents=True, exist_ok=True)
            write_json(config_path, cfg.to_dict())
            meta = metadata(cfg, device)
            if (out/"metadata.json").exists():
                original = json.loads((out/"metadata.json").read_text())
                if not compatible_resume_sources(original["source_sha256"], meta["source_sha256"]):
                    raise ValueError("Source code differs from this run's metadata; use the original code to resume or a new --out")
                if original["source_sha256"] != meta["source_sha256"]:
                    meta["resume_source_change"] = "Approved Sinkhorn memory fix; original hashes retained in metadata.json"
                write_json(out/"resume_environment.json", meta)
            else:
                write_json(out/"metadata.json", meta)
            torch.manual_seed(seed_for(seed, "model_init", case))
            mf, dp = make_models(cfg, device)
            timing = json.loads((out/"timing.json").read_text()) if args.resume and (out/"timing.json").exists() else {}
            timing["parameter_counts"] = {"mf":sum(p.numel() for p in mf.parameters()), "dp":sum(p.numel() for p in dp.parameters())}
            jobs.append(dict(cfg=cfg, out=out, mf=mf, dp=dp, timing=timing))
    # Share each training-stage progress bar across all requested runs.
    with threadpool_limits(limits=args.threads):
        with tqdm(total=sum(len(data_tasks(j["cfg"])) for j in jobs), desc="1/3 Data generation", dynamic_ncols=True) as bar:
            for j in jobs:
                with Timer() as t:
                    prepare_data(j["cfg"], j["out"], bar)
                j["timing"]["data_and_truth_seconds_this_invocation"] = t.seconds
                j["timing"]["data_and_truth_seconds_total"] = j["timing"].get("data_and_truth_seconds_total", 0.)+t.seconds
                write_json(j["out"]/"timing.json", j["timing"])
        with tqdm(total=sum((j["cfg"].mf_updates_per_a+j["cfg"].ft_updates_per_a)*len(j["cfg"].train_a) for j in jobs),
                  desc="2/3 MeanFlow training", dynamic_ncols=True) as bar:
            for j in jobs:
                with Timer(device) as t:
                    j["mf_selection"] = train_meanflow(j["cfg"], j["out"], j["mf"], bar, device, args.resume)
                j["timing"]["meanflow_seconds_this_invocation"] = t.seconds
                j["timing"]["meanflow_seconds_total"] = j["timing"].get("meanflow_seconds_total", 0.)+t.seconds
                write_json(j["out"]/"timing.json", j["timing"])
        with tqdm(total=sum(j["cfg"].dp_updates_per_a*len(j["cfg"].train_a) for j in jobs),
                  desc="3/3 DeepParticle training", dynamic_ncols=True) as bar:
            for j in jobs:
                with Timer(device) as t:
                    j["dp_selection"] = train_corrector(j["cfg"], j["out"], j["mf"], j["dp"], bar, device, args.resume)
                j["timing"]["deepparticle_seconds_this_invocation"] = t.seconds
                j["timing"]["deepparticle_seconds_total"] = j["timing"].get("deepparticle_seconds_total", 0.)+t.seconds
                write_json(j["out"]/"selection.json", dict(meanflow=j["mf_selection"], deepparticle=j["dp_selection"]))
                write_json(j["out"]/"timing.json", j["timing"])
        for j in jobs:
            cfg, out = j["cfg"], j["out"]
            print(f"Evaluating {cfg.case}, seed {cfg.seed}", flush=True)
            with Timer(device) as t:
                evaluate_figures(cfg, out, str(device))
            j["timing"]["final_evaluation_seconds"] = t.seconds
            write_json(out/"timing.json", j["timing"])
            print(f"Completed: {out}", flush=True)
    return 0
