"""Four-design experiment for where to place 40 training cells.

Arms, fixed before any training run of this experiment:

    sensitivity   greedy on the reference-cloud histogram-W2 rate s
    lhs           existing Latin hypercube, seed 20261107
    random        existing random subset, seed 20261108
    j             Bures coverage design, the same search that produced
                  corr(J, error) = -0.715. The search metric stays Bures
                  because that is the design already on record. Scoring of
                  the trained models uses 16-bin histogram W2.

s uses the reference clouds only. For each axis, s is the mean of the
one-sided rates W2 / |step| toward the neighbours that exist. Interior
cells therefore use both neighbours. The second difference is stored and
is not used to pick cells.

Pass / fail, MeanFlow row only, common held-out cells, three seeds:

    delta = mean(lhs) - mean(sensitivity)
    pass when delta > 2 * SE, SE = s_pool * sqrt(2/3)

A corrector-only improvement does not pass. Commands:

    python scripts/sensitivity_experiment.py self-test
    python scripts/sensitivity_experiment.py design
    python scripts/sensitivity_experiment.py train --design sensitivity --seed 88
    python scripts/sensitivity_experiment.py correct --design sensitivity --seed 88
    python scripts/sensitivity_experiment.py score --design sensitivity --seed 88
    python scripts/sensitivity_experiment.py verdict
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fullscale import grid as G  # noqa: E402
from fullscale.grid import Cell  # noqa: E402
from fullscale.lhs import latin_hypercube, random_subset  # noqa: E402
from fullscale.sensitivity import (  # noqa: E402
    DP_UPDATES_PER_CELL, LHS_SEED, MF_UPDATES_PER_CELL, MIN_SPACING, N_MU,
    N_SIGMA, N_TRAIN, SEEDS, common_held_out, min_spacing, select_by_sensitivity,
    two_se_decision, uv,
)

OUT = G.RESULTS / "sensitivity_experiment"
DESIGNS = OUT / "designs.json"


def log(text: str) -> None:
    print(text, flush=True)


def _points_from_design(design) -> list[tuple[int, int]]:
    return [(int(i), int(j)) for i, j in design.points]


def _cell(point: tuple[int, int]) -> Cell:
    return Cell(point[0], point[1])


def _rate(distance: float, step: float) -> float:
    return float(distance) / abs(float(step))


def reference_rates(load_reference) -> tuple[dict, dict]:
    """Return (s, curvature) keyed by (i, j).

    ``load_reference(i, j)`` returns the reference cloud, shape (N, 3).
    Histogram W2 is the repository's 16-bin exact OT.
    """
    from fullscale.evaluate import score_pair

    cache: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}

    def w2(a: tuple[int, int], b: tuple[int, int]) -> float:
        key = (a, b) if a <= b else (b, a)
        if key not in cache:
            cache[key] = float(score_pair(load_reference(*a), load_reference(*b), G.BINS)["w2"])
        return cache[key]

    scores: dict[tuple[int, int], float] = {}
    curvature: dict[tuple[int, int], float | None] = {}
    for i in range(N_SIGMA):
        for j in range(N_MU):
            gu, gv = [], []
            if i > 0:
                gu.append(_rate(w2((i, j), (i - 1, j)), uv(i, j)[0] - uv(i - 1, j)[0]))
            if i + 1 < N_SIGMA:
                gu.append(_rate(w2((i, j), (i + 1, j)), uv(i + 1, j)[0] - uv(i, j)[0]))
            if j > 0:
                gv.append(_rate(w2((i, j), (i, j - 1)), uv(i, j)[1] - uv(i, j - 1)[1]))
            if j + 1 < N_MU:
                gv.append(_rate(w2((i, j), (i, j + 1)), uv(i, j + 1)[1] - uv(i, j)[1]))
            g_u = float(np.mean(gu)) if gu else 0.0
            g_v = float(np.mean(gv)) if gv else 0.0
            scores[(i, j)] = float(np.hypot(g_u, g_v))
            c_u = abs(gu[1] - gu[0]) / 2.0 if len(gu) == 2 else None
            c_v = abs(gv[1] - gv[0]) / 2.0 if len(gv) == 2 else None
            if c_u is None and c_v is None:
                curvature[(i, j)] = None
            else:
                curvature[(i, j)] = float(np.hypot(0.0 if c_u is None else c_u,
                                                   0.0 if c_v is None else c_v))
    return scores, curvature


def _dump_points(points: list[tuple[int, int]]) -> list[dict]:
    return [
        {"i": i, "j": j, "key": Cell(i, j).key,
         "sigma": float(G.SIGMA_GRID[i]), "mu": float(G.MU_GRID[j])}
        for i, j in points
    ]


def build_designs(scores: dict[tuple[int, int], float] | None,
                  curvature: dict | None) -> dict:
    lhs = _points_from_design(latin_hypercube(N_TRAIN, seed=LHS_SEED))
    rnd = _points_from_design(random_subset(N_TRAIN, seed=LHS_SEED + 1))
    if scores is None:
        sensitivity: list[tuple[int, int]] = []
    else:
        sensitivity = select_by_sensitivity(scores)
    designs = {"sensitivity": sensitivity, "lhs": lhs, "random": rnd}
    held = common_held_out({k: v for k, v in designs.items() if v})
    payload = {
        "schema": "sensitivity_experiment_v1",
        "min_spacing": MIN_SPACING,
        "n_train": N_TRAIN,
        "seeds": list(SEEDS),
        "mf_updates_per_cell": MF_UPDATES_PER_CELL,
        "dp_updates_per_cell": DP_UPDATES_PER_CELL,
        "score": "mean one-sided 16-bin histogram W2 per unit normalised index step",
        "designs": {},
        "common_held_out": _dump_points(held),
        "n_common_held_out": len(held),
    }
    for name, points in designs.items():
        payload["designs"][name] = {
            "points": _dump_points(points),
            "n": len(points),
            "min_spacing": None if len(points) < 2 else min_spacing(points),
        }
    if scores is not None:
        payload["sensitivity_scores"] = [
            {"i": i, "j": j, "s": scores[(i, j)],
             "curvature": None if curvature is None else curvature[(i, j)]}
            for i in range(N_SIGMA) for j in range(N_MU)
        ]
    return payload


def _load_designs() -> dict:
    if not DESIGNS.is_file():
        raise SystemExit(f"missing {DESIGNS}; run the design command first")
    return json.loads(DESIGNS.read_text(encoding="utf-8"))


def _arm_points(payload: dict, name: str) -> list[Cell]:
    return [Cell(int(p["i"]), int(p["j"])) for p in payload["designs"][name]["points"]]


def cmd_self_test(_args) -> int:
    # Spacing: adjacent sigma is 1/19, below 0.1053, so a whole row cannot be taken densely.
    row = {(i, 0): 100.0 - i for i in range(N_SIGMA)}
    row.update({(i, j): float(j) for i in range(N_SIGMA) for j in range(1, N_MU)})
    picked = select_by_sensitivity(row)
    if len(picked) != N_TRAIN:
        raise SystemExit(f"self-test: expected {N_TRAIN} points, got {len(picked)}")
    if min_spacing(picked) < MIN_SPACING - 1e-12:
        raise SystemExit(f"self-test: spacing {min_spacing(picked)} < {MIN_SPACING}")
    # Highest score is (0, 0). Its sigma-neighbour (1, 0) is too close.
    if (1, 0) in picked:
        raise SystemExit("self-test: accepted a pair closer than the spacing constraint")

    # The numerical example in the idea log: sd 0.01, a gain of 0.005 fails, 0.020 passes.
    fail = two_se_decision([0.120, 0.130, 0.110], [0.125, 0.135, 0.115])
    # means 0.120 vs 0.125, delta 0.005
    if fail["passed"]:
        raise SystemExit(f"self-test: delta 0.005 should fail, got {fail}")
    ok = two_se_decision([0.100, 0.110, 0.090], [0.120, 0.130, 0.110])
    if not ok["passed"]:
        raise SystemExit(f"self-test: delta 0.020 should pass, got {ok}")
    if ok["threshold"] <= 0.016 or ok["threshold"] >= 0.017:
        raise SystemExit(f"self-test: 2 SE for sd=0.01 should be about 0.0163, got {ok['threshold']}")

    designs = {
        "a": [(0, 0), (2, 0)],
        "b": [(0, 1)],
    }
    held = common_held_out(designs)
    if (0, 0) in held or (2, 0) in held or (0, 1) in held:
        raise SystemExit("self-test: held-out contains a training cell")
    if len(held) != N_SIGMA * N_MU - 3:
        raise SystemExit("self-test: held-out count")
    log("self-test passed")
    log(f"  example fail: delta={fail['delta']:.4f}  2 SE={fail['threshold']:.4f}")
    log(f"  example pass: delta={ok['delta']:.4f}  2 SE={ok['threshold']:.4f}")
    return 0


def cmd_design(_args) -> int:
    from fullscale.evaluate import score_pair
    from fullscale.ioptimal import ioptimal_design, load_or_build
    from fullscale.train import load_cell

    missing = [Cell(i, j).key for i in range(N_SIGMA) for j in range(N_MU)
               if not (G.DATA / "clouds" / f"{Cell(i, j).key}.npz").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} reference clouds are missing, "
                         f"first {missing[:3]}. Generate them with python -m fullscale.generate")

    def load_reference(i: int, j: int) -> np.ndarray:
        return load_cell(Cell(i, j))["clouds"]["reference"]

    log("scoring neighbouring reference clouds with 16-bin histogram W2")
    # Touch score_pair so a broken import fails before the long loop.
    _ = score_pair
    scores, curvature = reference_rates(load_reference)
    payload = build_designs(scores, curvature)
    sens = payload["designs"]["sensitivity"]
    if sens["n"] != N_TRAIN:
        raise SystemExit(f"sensitivity design has {sens['n']} cells, need {N_TRAIN}. "
                         "The spacing constraint cannot be filled. Stop and rewrite the rule.")
    if sens["min_spacing"] < MIN_SPACING - 1e-12:
        raise SystemExit("sensitivity design violated the spacing constraint")

    cells = G.full_grid()
    geometry = load_or_build(cells, OUT / "bures_distance.npy", log=log)
    keys = [c.key for c in cells]
    j_result = ioptimal_design(
        geometry, N_TRAIN, min_spacing=MIN_SPACING,
        candidate_keys=keys, domain_keys=keys, seed=LHS_SEED, log=log,
    )
    j_points = []
    for key in j_result["cells"]:
        cell = next(c for c in cells if c.key == key)
        j_points.append((cell.i, cell.j))
    payload["designs"]["j"] = {
        "points": _dump_points(j_points),
        "n": len(j_points),
        "min_spacing": j_result["min_spacing"],
        "min_spacing_constraint": j_result["min_spacing_constraint"],
        "bures_objective": j_result["w2_objective"],
        "search_metric": "bures_wasserstein",
    }
    all_designs = {name: [(p["i"], p["j"]) for p in arm["points"]]
                   for name, arm in payload["designs"].items()}
    held = common_held_out(all_designs)
    payload["common_held_out"] = _dump_points(held)
    payload["n_common_held_out"] = len(held)
    OUT.mkdir(parents=True, exist_ok=True)
    DESIGNS.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"wrote {DESIGNS}")
    for name, arm in payload["designs"].items():
        log(f"  {name}: n={arm['n']}  min_spacing={arm['min_spacing']}")
    log(f"  common held-out cells: {len(held)}")
    return 0


def cmd_train(args) -> int:
    from fullscale.grid import Config
    from fullscale.train import train_two_param

    payload = _load_designs()
    cells = _arm_points(payload, args.design)
    if len(cells) != N_TRAIN:
        raise SystemExit(f"{args.design} has {len(cells)} cells")
    out = OUT / "runs" / args.design / f"seed{args.seed}"
    config = Config(device=args.device)
    steps = args.updates_per_cell * len(cells)
    log(f"{args.design} seed {args.seed}: {len(cells)} cells, {args.updates_per_cell} updates/cell")
    result = train_two_param(cells, config, out, steps=steps, batch_size=args.batch_size,
                             seed=args.seed, cuda_graph=args.cuda_graph)
    (out / "run.json").write_text(json.dumps({
        "design": args.design, "seed": args.seed,
        "updates_per_cell": args.updates_per_cell, **result,
    }, indent=2), encoding="utf-8")
    return 0


def cmd_correct(args) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    from fullscale.grid import Config
    from fullscale.train import load_two
    from dp_two_param import train_corrector

    payload = _load_designs()
    cells = _arm_points(payload, args.design)
    run = OUT / "runs" / args.design / f"seed{args.seed}"
    ckpt = run / "mf_two_param.pt"
    if not ckpt.is_file():
        raise SystemExit(f"missing {ckpt}")
    model, _meta = load_two(ckpt, args.device)
    config = Config(device=args.device)
    trained = train_corrector(
        model, cells, config, updates_per_cell=args.updates_per_cell,
        batch=args.batch, alpha=1.0, blocks=2, residual_weight=1.0,
        ot_refresh=10, lr=1e-4, seed=args.seed, log=log,
    )
    corrector = trained.pop("model")
    path = run / "corrector.pt"
    import torch
    torch.save({"model": {k: v.detach().cpu().clone() for k, v in corrector.state_dict().items()},
                "seed": args.seed, "design": args.design,
                "updates_per_cell": args.updates_per_cell}, path)
    (run / "corrector.json").write_text(json.dumps({
        "design": args.design, "seed": args.seed, "checkpoint": str(path), **trained,
    }, indent=2), encoding="utf-8")
    log(f"wrote {path}")
    return 0


def _models(design: str, seed: int, kind: str):
    import torch
    from fullscale.train import load_two
    from dp_two_param import TwoParamCorrector

    run = OUT / "runs" / design / f"seed{seed}"
    model, _meta = load_two(run / "mf_two_param.pt", "cuda")
    corrector = None
    if kind == "dp":
        blob = torch.load(run / "corrector.pt", map_location="cpu", weights_only=True)
        corrector = TwoParamCorrector().to("cuda")
        corrector.load_state_dict(blob["model"])
        corrector.eval()
    return model, corrector


def _predict_with(model, corrector, kind: str, cell: Cell) -> np.ndarray:
    import torch
    from fullscale.model import sample_two_param
    from fullscale.train import load_cell
    from dp_two_param import apply_corrector

    source = torch.from_numpy(load_cell(cell)["clouds"]["source"])
    with torch.no_grad():
        mf = sample_two_param(model, source, cell.sigma, cell.mu)
    if kind == "mf":
        return mf.cpu().numpy().astype(np.float32)
    return apply_corrector(corrector, mf, cell.sigma, cell.mu)


def cmd_score(args) -> int:
    from fullscale.evaluate import score_many
    from fullscale.train import load_cell

    payload = _load_designs()
    if getattr(args, "heldout_json", None):
        held_rows = json.loads(Path(args.heldout_json).read_text(encoding="utf-8"))
        held = [Cell(int(p["i"]), int(p["j"])) for p in held_rows]
    else:
        held = [Cell(int(p["i"]), int(p["j"])) for p in payload["common_held_out"]]
    model, corrector = _models(args.design, args.seed, args.kind)
    pairs = {}
    for cell in held:
        reference = load_cell(cell)["clouds"]["reference"]
        prediction = _predict_with(model, corrector, args.kind, cell)
        pairs[cell.key] = (reference, prediction)
    rows = score_many(pairs, bins=G.BINS, workers=args.workers, log=log)
    if getattr(args, "heldout_json", None):
        name = f"heldout_{args.kind}_{Path(args.heldout_json).stem}.json"
    else:
        name = f"heldout_{args.kind}.json"
    out = OUT / "runs" / args.design / f"seed{args.seed}" / name
    summary = {
        "design": args.design, "seed": args.seed, "kind": args.kind,
        "n_held_out": len(rows),
        "mean_w2": float(np.mean([r["w2"] for r in rows])),
        "rows": rows,
    }
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"{args.design} seed {args.seed} {args.kind}: mean W2 {summary['mean_w2']:.5f} -> {out}")
    return 0


def _mu_table(kind: str) -> dict:
    """Mean held-out W2 by mu, averaged over seeds, for the registered comparison."""
    payload = _load_designs()
    mu_of = {p["key"]: p["mu"] for p in payload["common_held_out"]}
    table = {}
    for design in ("sensitivity", "lhs", "random", "j"):
        by_mu: dict[float, list[float]] = {}
        for seed in SEEDS:
            path = OUT / "runs" / design / f"seed{seed}" / f"heldout_{kind}.json"
            if not path.is_file():
                continue
            for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
                mu = mu_of.get(row["key"])
                if mu is None:
                    continue
                by_mu.setdefault(mu, []).append(row["w2"])
        table[design] = {f"{mu:.4g}": float(np.mean(values)) for mu, values in sorted(by_mu.items())}
    return table


def cmd_finish(args) -> int:
    """Score MeanFlow, train correctors, score them, then apply the 2 SE rule."""
    designs = ("sensitivity", "lhs", "random", "j")
    for design in designs:
        for seed in SEEDS:
            held = OUT / "runs" / design / f"seed{seed}" / "heldout_mf.json"
            ckpt = OUT / "runs" / design / f"seed{seed}" / "mf_two_param.pt"
            if not ckpt.is_file():
                log(f"missing checkpoint {design} seed {seed}")
                continue
            if not held.is_file():
                cmd_score(argparse.Namespace(
                    design=design, seed=seed, kind="mf", workers=args.workers, heldout_json=None,
                ))
    for design in designs:
        for seed in SEEDS:
            run = OUT / "runs" / design / f"seed{seed}"
            if not (run / "mf_two_param.pt").is_file():
                continue
            if not (run / "corrector.pt").is_file():
                try:
                    cmd_correct(argparse.Namespace(
                        design=design, seed=seed, updates_per_cell=DP_UPDATES_PER_CELL,
                        batch=2000, device=args.device,
                    ))
                except Exception as exc:
                    log(f"corrector failed {design} seed {seed}: {exc}")
                    continue
            if not (run / "heldout_dp.json").is_file():
                cmd_score(argparse.Namespace(
                    design=design, seed=seed, kind="dp", workers=args.workers, heldout_json=None,
                ))
    cmd_verdict(argparse.Namespace())
    breakdown = {"mf": _mu_table("mf"), "dp": _mu_table("dp")}
    path = OUT / "by_mu.json"
    path.write_text(json.dumps(breakdown, indent=2), encoding="utf-8")
    log(f"wrote {path}")
    return 0


def cmd_posthoc(args) -> int:
    """Scale-free neighbour rate, trained after the registered comparison.

    Each cloud is divided by its own root-mean-square radius before the
    histogram W2, so a large cloud is not automatically a high score. This
    does not replace the frozen sensitivity design.
    """
    from fullscale.grid import Config
    from fullscale.train import load_cell, train_two_param

    def load_scaled(i: int, j: int) -> np.ndarray:
        points = load_cell(Cell(i, j))["clouds"]["reference"].astype(np.float64)
        centre = points.mean(axis=0, keepdims=True)
        rms = float(np.sqrt(((points - centre) ** 2).mean()))
        return points / max(rms, 1e-8)

    log("scoring scale-free neighbour rates")
    scores, curvature = reference_rates(load_scaled)
    chosen = select_by_sensitivity(scores)
    if len(chosen) != N_TRAIN or min_spacing(chosen) < MIN_SPACING - 1e-12:
        raise SystemExit(f"posthoc design failed: n={len(chosen)} spacing={min_spacing(chosen)}")
    payload = _load_designs()
    lhs = [(int(p["i"]), int(p["j"])) for p in payload["designs"]["lhs"]["points"]]
    held = common_held_out({"shape": chosen, "lhs": lhs})
    record = {
        "note": "posthoc scale-free rate; not the registered comparison",
        "points": _dump_points(chosen),
        "held_out": _dump_points(held),
        "n_held_out": len(held),
        "min_spacing": min_spacing(chosen),
        "mu_counts": {},
    }
    for _i, j in chosen:
        mu = float(G.MU_GRID[j])
        record["mu_counts"][f"{mu:.4g}"] = record["mu_counts"].get(f"{mu:.4g}", 0) + 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "posthoc_shape.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    held_path = OUT / "posthoc_heldout.json"
    held_path.write_text(json.dumps(record["held_out"]), encoding="utf-8")
    log(f"posthoc held-out {len(held)}  mu counts {record['mu_counts']}")
    cells = [_cell(p) for p in chosen]
    config = Config(device=args.device)
    steps = MF_UPDATES_PER_CELL * len(cells)
    for seed in SEEDS:
        out = OUT / "runs" / "shape" / f"seed{seed}"
        if not (out / "mf_two_param.pt").is_file():
            train_two_param(cells, config, out, steps=steps, batch_size=4096,
                            seed=seed, cuda_graph=True)
        shape_score = out / "heldout_mf_posthoc_heldout.json"
        if not shape_score.is_file():
            cmd_score(argparse.Namespace(
                design="shape", seed=seed, kind="mf", workers=args.workers,
                heldout_json=str(held_path),
            ))
        lhs_out = OUT / "runs" / "lhs" / f"seed{seed}" / "heldout_mf_posthoc_heldout.json"
        if not lhs_out.is_file():
            cmd_score(argparse.Namespace(
                design="lhs", seed=seed, kind="mf", workers=args.workers,
                heldout_json=str(held_path),
            ))
    shape_vals, lhs_vals = [], []
    for seed in SEEDS:
        shape_vals.append(json.loads((OUT / "runs" / "shape" / f"seed{seed}" / "heldout_mf_posthoc_heldout.json").read_text())["mean_w2"])
        lhs_vals.append(json.loads((OUT / "runs" / "lhs" / f"seed{seed}" / "heldout_mf_posthoc_heldout.json").read_text())["mean_w2"])
    decision = two_se_decision(shape_vals, lhs_vals)
    decision["label"] = "posthoc_scale_free_vs_lhs"
    decision["shape_means"] = shape_vals
    decision["lhs_means"] = lhs_vals
    (OUT / "posthoc_verdict.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    log(f"posthoc delta={decision['delta']:.5f}  2 SE={decision['threshold']:.5f}  passed={decision['passed']}")
    return 0


def cmd_normalize(args) -> int:
    """Equalize the two log-parameters, then compare with the trained log10 models.

    Same 40 Latin-hypercube cells, same 32,000 updates per cell, seeds 88/89/90.
    The held-out set is every cell the Latin hypercube did not train on.
    Extra seeds are not part of this run.
    """
    from fullscale.grid import Config
    from fullscale.train import train_two_param

    payload = _load_designs()
    lhs = [(int(p["i"]), int(p["j"])) for p in payload["designs"]["lhs"]["points"]]
    trained = set(lhs)
    held = [(i, j) for i in range(N_SIGMA) for j in range(N_MU) if (i, j) not in trained]
    OUT.mkdir(parents=True, exist_ok=True)
    held_path = OUT / "lhs_only_heldout.json"
    held_path.write_text(json.dumps(_dump_points(held)), encoding="utf-8")
    log(f"normalization held-out {len(held)} cells")
    cells = [_cell(p) for p in lhs]
    config = Config(device=args.device)
    steps = MF_UPDATES_PER_CELL * len(cells)
    score_name = "heldout_mf_lhs_only_heldout.json"
    for mode in ("log10_norm", "unit01"):
        for seed in SEEDS:
            out = OUT / "runs" / mode / f"seed{seed}"
            if not (out / "mf_two_param.pt").is_file():
                train_two_param(cells, config, out, steps=steps, batch_size=4096,
                                seed=seed, conditioning=mode, cuda_graph=True)
            if not (out / score_name).is_file():
                cmd_score(argparse.Namespace(
                    design=mode, seed=seed, kind="mf", workers=args.workers,
                    heldout_json=str(held_path),
                ))
    for seed in SEEDS:
        lhs_score = OUT / "runs" / "lhs" / f"seed{seed}" / score_name
        if not lhs_score.is_file():
            cmd_score(argparse.Namespace(
                design="lhs", seed=seed, kind="mf", workers=args.workers,
                heldout_json=str(held_path),
            ))
    base = [json.loads((OUT / "runs" / "lhs" / f"seed{s}" / score_name).read_text())["mean_w2"]
            for s in SEEDS]
    report = {"held_out": len(held), "log10": base}
    for mode in ("log10_norm", "unit01"):
        vals = [json.loads((OUT / "runs" / mode / f"seed{s}" / score_name).read_text())["mean_w2"]
                for s in SEEDS]
        decision = two_se_decision(vals, base)
        decision["means"] = vals
        report[mode] = decision
        log(f"{mode} delta={decision['delta']:.5f}  2 SE={decision['threshold']:.5f}  "
            f"passed={decision['passed']}")
    (OUT / "normalization_verdict.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"wrote {OUT / 'normalization_verdict.json'}")
    return 0


def cmd_queue(args) -> int:
    """Train MeanFlow for every design and seed, skipping finished checkpoints."""
    _load_designs()
    failures = []
    for design in ("sensitivity", "lhs", "random", "j"):
        for seed in SEEDS:
            ckpt = OUT / "runs" / design / f"seed{seed}" / "mf_two_param.pt"
            if ckpt.is_file() and not args.force:
                log(f"skip {design} seed {seed}: {ckpt.name} exists")
                continue
            log(f"queue: {design} seed {seed}")
            try:
                cmd_train(argparse.Namespace(
                    design=design, seed=seed,
                    updates_per_cell=args.updates_per_cell,
                    batch_size=args.batch_size, device=args.device,
                    cuda_graph=args.cuda_graph,
                ))
            except Exception as exc:
                failures.append(f"{design} seed {seed}: {exc}")
                log(f"FAILED {design} seed {seed}: {exc}")
    if failures:
        (OUT / "queue_errors.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
        log(f"{len(failures)} runs failed")
        return 1
    log("queue finished")
    return 0


def cmd_verdict(_args) -> int:
    arms = {}
    for design in ("sensitivity", "lhs", "random", "j"):
        for kind in ("mf", "dp"):
            values = []
            for seed in SEEDS:
                path = OUT / "runs" / design / f"seed{seed}" / f"heldout_{kind}.json"
                if not path.is_file():
                    log(f"missing {path}")
                    continue
                values.append(json.loads(path.read_text(encoding="utf-8"))["mean_w2"])
            arms[f"{design}_{kind}"] = values
    if len(arms.get("sensitivity_mf", [])) < 2 or len(arms.get("lhs_mf", [])) < 2:
        raise SystemExit("not enough MeanFlow seeds to apply the 2 SE rule")
    mf = two_se_decision(arms["sensitivity_mf"], arms["lhs_mf"])
    report = {"meanflow": mf, "arms": {k: v for k, v in arms.items() if v}}
    if len(arms.get("sensitivity_dp", [])) >= 2 and len(arms.get("lhs_dp", [])) >= 2:
        report["corrector"] = two_se_decision(arms["sensitivity_dp"], arms["lhs_dp"])
    report["decision"] = "pass" if mf["passed"] else "stop"
    path = OUT / "verdict.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"MeanFlow delta={mf['delta']:.5f}  2 SE={mf['threshold']:.5f}  {report['decision']}")
    log(f"wrote {path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test").set_defaults(func=cmd_self_test)
    sub.add_parser("design").set_defaults(func=cmd_design)
    train = sub.add_parser("train")
    train.add_argument("--design", required=True, choices=("sensitivity", "lhs", "random", "j"))
    train.add_argument("--seed", type=int, default=88)
    train.add_argument("--updates-per-cell", type=int, default=MF_UPDATES_PER_CELL)
    train.add_argument("--batch-size", type=int, default=4096)
    train.add_argument("--device", default="cuda")
    train.add_argument("--cuda-graph", action="store_true")
    train.set_defaults(func=cmd_train)
    correct = sub.add_parser("correct")
    correct.add_argument("--design", required=True, choices=("sensitivity", "lhs", "random", "j"))
    correct.add_argument("--seed", type=int, default=88)
    correct.add_argument("--updates-per-cell", type=int, default=DP_UPDATES_PER_CELL)
    correct.add_argument("--batch", type=int, default=2000)
    correct.add_argument("--device", default="cuda")
    correct.set_defaults(func=cmd_correct)
    score = sub.add_parser("score")
    score.add_argument("--design", required=True, choices=("sensitivity", "lhs", "random", "j"))
    score.add_argument("--seed", type=int, default=88)
    score.add_argument("--kind", required=True, choices=("mf", "dp"))
    score.add_argument("--workers", type=int, default=4)
    score.add_argument("--heldout-json", default=None)
    score.set_defaults(func=cmd_score)
    finish = sub.add_parser("finish")
    finish.add_argument("--workers", type=int, default=4)
    finish.add_argument("--device", default="cuda")
    finish.set_defaults(func=cmd_finish)
    post = sub.add_parser("posthoc")
    post.add_argument("--workers", type=int, default=4)
    post.add_argument("--device", default="cuda")
    post.set_defaults(func=cmd_posthoc)
    norm = sub.add_parser("normalize")
    norm.add_argument("--workers", type=int, default=4)
    norm.add_argument("--device", default="cuda")
    norm.set_defaults(func=cmd_normalize)
    sub.add_parser("verdict").set_defaults(func=cmd_verdict)
    queue = sub.add_parser("queue")
    queue.add_argument("--updates-per-cell", type=int, default=MF_UPDATES_PER_CELL)
    queue.add_argument("--batch-size", type=int, default=4096)
    queue.add_argument("--device", default="cuda")
    queue.add_argument("--cuda-graph", action="store_true")
    queue.add_argument("--force", action="store_true")
    queue.set_defaults(func=cmd_queue)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
