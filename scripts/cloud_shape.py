"""P5: matched direct/shape MF and a frozen-output calibration control, seed 88."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fullscale import evaluate, grid as G
from scripts import cloud_conditioning as queue, decompose_transport as transport
from scripts.review_wave import review

OUT = queue.exp.OUT / "p5_extrapolation_v1"
STEPS = 45 * 32_000


def manifest():
    path = G.RESULTS / "transport_s88"
    checked = review(queue.read(queue.exp.OUT / "physical_zscore_report.json"),
                     queue.read(path / "summary.json"), path / "detail.csv")
    share = checked["models"]["mf"]["mu_extrap"]["share"]["scale_sq"]
    if share < .2:
        raise ValueError("P4 scale share below the predeclared 20% gate")
    keys = queue.read(transport.BASE / "summary_s88.json")["train_cells"]
    lookup = {c.key: c for c in G.full_grid()}
    regions = transport.regions(keys)
    if len(keys) != 45 or sum(v == "mu_extrap" for v in regions.values()) != 15:
        raise ValueError("wrong P5 training design")
    print(f"KS_P4: mu-only scale share={share:.3%}", flush=True)
    return [lookup[k] for k in keys], regions


def ridge_diagnostic(cells):
    """Fit a cheap moment model before any new neural training; omit top in-box mu."""
    from fullscale import scale_shape as ss
    from fullscale.train import load_cell

    centers, radii = [], []
    for c in cells:
        points = load_cell(c)["clouds"]["reference"].astype(np.float64)
        centers.append(points.mean(0))
        radii.append(float(np.sqrt(((points-centers[-1])**2).sum(1).mean())))
    top = max(c.mu for c in cells)
    train = [i for i, c in enumerate(cells) if c.mu < top]
    held = [i for i, c in enumerate(cells) if c.mu == top]
    spec = ss.fit([cells[i] for i in train], np.asarray(centers)[train], np.asarray(radii)[train])
    errors = [ss.predict(spec, cells[i].sigma, cells[i].mu)[1]-radii[i] for i in held]
    result = {"held_mu": top, "held_keys": [cells[i].key for i in held],
              "radius_rmse": float(np.sqrt(np.mean(np.square(errors))))}
    print("KS_RIDGE:", result, flush=True)
    return result, ss.fit(cells, centers, radii)


def model_for(cells, shape, seed=88):
    from fullscale.train import train_two_param, load_two

    arm = "shape" if shape else "direct"
    folder = OUT / arm / f"seed{seed}"
    ckpt = folder / "mf_two_param.pt"
    log = folder / "training_log.json"
    print(f"KS_ARM: P5 {arm}, log10 mixed, seed={seed}, reuse={ckpt.exists()}", flush=True)
    if not ckpt.is_file():
        if log.exists():
            raise RuntimeError(f"missing expected checkpoint: {ckpt}")
        train_two_param(cells, G.Config(device="cuda"), folder, steps=STEPS, batch_size=4096,
                        seed=seed, cuda_graph=True, max_ms_per_step=1., shape_target=shape)
    model, meta = load_two(ckpt, "cuda")
    info = queue.read(log)
    if (bool(meta.get("moment_spec")) != shape or meta["seed"] != seed
            or meta["cells"] != [c.key for c in cells] or meta["step"] != STEPS
            or model.conditioning != "log10" or info["cell_sampling"] != "mixed"
            or not info["cuda_graph"] or info["batch_size"] != 4096 or info["lr"] != 1e-3
            or meta["n_train"] != G.N_PARTICLES or meta["bins"] != G.BINS):
        raise RuntimeError(f"unexpected P5 checkpoint protocol: {ckpt}")
    return model


def score(payload):
    cell, region, ref, predictions = payload
    return [dict(key=cell.key, sigma=cell.sigma, mu=cell.mu, region=region, **row)
            for row in transport.score_cell(ref, predictions)]


def predictions(cell, direct, shape):
    import torch
    from fullscale.scale_shape import normalize, restore
    from fullscale.model import sample_two_param
    from fullscale.train import load_cell

    clouds = load_cell(cell)["clouds"]
    args = torch.from_numpy(clouds["source"]), cell.sigma, cell.mu
    raw = sample_two_param(direct, *args)
    unit, _, _ = normalize(raw[None])
    calibrated = restore(unit[0], shape.moment_spec, cell.sigma, cell.mu)
    learned = sample_two_param(shape, *args)
    return clouds["reference"], {"direct": raw.numpy(), "calibrated": calibrated.numpy(),
                                 "shape": learned.numpy()}


def evaluate_models(regions, predict, folder, metadata):
    held = [c for c in G.full_grid() if regions[c.key] != "train"]
    rows = []
    print(f"KS_SCORE: {folder.name}, {len(held)} unseen cells, shared grid", flush=True)
    # Spawn instead of forking a CUDA context. Limit the number of clouds in flight.
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        for start in range(0, len(held), 8):
            inputs = [(c, regions[c.key], *predict(c))
                      for c in held[start:start+8]]
            for scores in pool.map(score, inputs):
                rows.extend(scores)
            print(f"KS_SCORE: {start+len(inputs)}/{len(held)} cells", flush=True)
    stats = transport.aggregate(rows)
    for name, groups in stats.items():
        for region, data in groups.items():
            group = [r for r in rows if r["model"] == name and region in ("all", r["region"])]
            data["radius_rmse"] = float(np.sqrt(data["mean"]["scale_sq"]))
            data["unit_shape_w2"] = float(np.mean([
                np.sqrt(r["shape_sq"] / (r["pred_rms"]*r["ref_rms"])) for r in group]))
            data["p90"] = float(np.quantile([r["w2"] for r in group], .9))
        print(name, {k: round(v["mean"]["w2"], 6) for k, v in groups.items()}, flush=True)
    evaluate.write_csv(folder / "detail.csv", rows)
    summary = folder / "summary.json"
    tmp = summary.with_suffix(".tmp")
    tmp.write_text(json.dumps({"complete": True, **metadata, "models": stats},
                              indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(summary)
    return stats


def run_seed(cells, regions, seed, folder):
    diag, spec = ridge_diagnostic(cells)
    direct = model_for(cells, False, seed)
    shape = model_for(cells, True, seed)
    if not np.allclose(shape.moment_spec["coefficients"], spec["coefficients"],
                       atol=2e-4, rtol=1e-3):
        raise ValueError("saved predictor differs from the 45-cell fit")
    return evaluate_models(regions, lambda c: predictions(c, direct, shape), folder,
                           {"seed": seed, "training": [c.key for c in cells],
                            "ridge_validation": diag})


def main():
    if sys.argv[1:] != ["--execute"]:
        raise SystemExit("Start from launch_research.py --p5 on the client")
    summary = OUT / "summary.json"
    if summary.is_file():
        if queue.read(summary).get("complete"):
            print("KS_SKIP: completed P5 seed 88", flush=True)
            return
        raise RuntimeError("incomplete P5 summary; inspect before continuing")
    queue.preflight()
    cells, regions = manifest()
    run_seed(cells, regions, 88, OUT)


if __name__ == "__main__":
    main()
