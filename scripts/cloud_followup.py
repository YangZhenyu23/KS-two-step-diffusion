"""Bitahub-only P5 follow-up, run under the same exclusive GPU lock as the pilot."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cloud_shape as p5
from fullscale import grid as G

OUT = p5.OUT / "followup_v1"
MU = "mu_extrap"
INSIDE = "interpolation"
ARMS = ("direct", "calibrated", "shape")


def record(name, data):
    tmp = OUT / f"{name}.tmp"
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(OUT / f"{name}.json")
    print(f"KS_DECISION: {name} {json.dumps(data, allow_nan=False)}", flush=True)


def checked(folder, seed, cells, regions, names):
    """Reject stale splits, partial output and incorrect averages before scheduling."""
    report = p5.queue.read(folder / "summary.json")
    if (report.get("complete") is not True or report["seed"] != seed
            or report["training"] != [c.key for c in cells]
            or set(report["models"]) != set(names)):
        raise ValueError(f"unmatched report: {folder}")
    expected = {(k, a) for k, z in regions.items() if z != "train" for a in names}
    if len(expected) != 155 * len(names):
        raise ValueError("expected 155 non-training cells")
    rows = []
    with (folder / "detail.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key, arm = row["key"], row["model"]
            if (key, arm) not in expected or row["region"] != regions[key]:
                raise ValueError(f"unexpected {key}/{arm}")
            expected.remove((key, arm))
            for field in ("w2", "w2_squared", "scale_sq", "shape_sq", "center_sq",
                          "pred_rms", "ref_rms", "variance_ratio", "reconstruction_error"):
                row[field] = float(row[field])
                if not math.isfinite(row[field]) or row[field] < 0:
                    raise ValueError(f"invalid {key}/{field}")
            if (abs(row["w2"]**2 - row["w2_squared"]) > 1e-8
                    or abs(sum(row[k] for k in p5.transport.PARTS) - row["w2_squared"]) > 1e-8
                    or min(row["ref_rms"], row["pred_rms"]) <= 0):
                raise ValueError(f"invalid decomposition at {key}")
            rows.append(row)
    if expected:
        raise ValueError(f"missing {len(expected)} predictions")
    models = p5.transport.aggregate(rows)
    for arm, groups in models.items():
        for region, group in groups.items():
            saved = report["models"][arm][region]
            if group["n"] != saved["n"] or abs(saved["mean"]["w2"] - group["mean"]["w2"]) > 1e-10:
                raise ValueError("W2 summary mismatch")
            group["radius_rmse"] = math.sqrt(group["mean"]["scale_sq"])
            group["unit_shape_w2"] = float(np.mean([
                math.sqrt(r["shape_sq"] / (r["ref_rms"] * r["pred_rms"]))
                for r in rows if r["model"] == arm and region in ("all", r["region"])]))
    return models


def metric(stats, arm, zone=MU, key="w2"):
    group = stats[arm][zone]
    return group["mean"]["w2"] if key == "w2" else group[key]


def decide(reports):
    def values(arm, region=MU, key="w2"):
        return [metric(s, arm, region, key) for s in reports]

    def avg(*args):
        return float(np.mean(values(*args)))

    primary = {arm: avg(arm) for arm in ARMS}
    checks = {
        "beats_direct": primary["shape"] < primary["direct"],
        "beats_calibration": primary["shape"] < primary["calibrated"],
        "unit_shape_improved": avg("shape", MU, "unit_shape_w2") < avg("direct", MU, "unit_shape_w2"),
        "inside_ok": avg("shape", INSIDE) <= 1.05 * avg("direct", INSIDE),
    }
    passed = all(checks.values())
    result = {"n_seeds": len(reports), "mu_w2": primary, "checks": checks,
              "inside_w2": {arm: avg(arm, INSIDE) for arm in ARMS}}
    if len(reports) == 1:
        result["next"] = "paired_89_90" if passed else "covariance_diagnostic"
    elif len(reports) == 3:
        comparison = p5.queue.compare(values("shape"), values("direct"))
        checks["two_se"] = comparison["passed"]
        checks["radius_ok"] = avg("shape", MU, "radius_rmse") <= avg("direct", MU, "radius_rmse")
        result["comparison"] = comparison
        result["next"] = "paired_dp" if all(checks.values()) else "covariance_diagnostic"
    else:
        raise ValueError("decisions require the pilot or all three seeds")
    return result


def matrix_power(matrix, exponent):
    eig, vectors = np.linalg.eigh(matrix)
    if eig.min() <= 1e-12:
        raise ValueError("singular covariance")
    return (vectors * eig**exponent) @ vectors.T


def covariance_diagnostic(cells, regions, seed=88):
    """Predict anisotropy from training clouds only; retain the same total RMS."""
    from fullscale import scale_shape as ss
    from fullscale.train import load_cell

    folder = OUT / f"covariance{seed}"
    folder.mkdir(exist_ok=True)
    if not (folder / "summary.json").is_file():
        x, y = [], []
        for c in cells:
            ref = load_cell(c)["clouds"]["reference"]
            cov = np.cov(ref, rowvar=False, bias=True)
            eig, vectors = np.linalg.eigh(cov / np.trace(cov))
            y.append(((vectors * np.log(eig)) @ vectors.T).ravel())
            x.append(ss.features(c.sigma, c.mu)[0])
        x = np.asarray(x)
        coeff = np.linalg.solve(x.T @ x + .001*np.diag([0, 1, 1, 1, 1, 1]), x.T @ y)
        direct = p5.model_for(cells, False, seed)
        shape = p5.model_for(cells, True, seed)

        def predict(c):
            reference, pred = p5.predictions(c, direct, shape)
            log_cov = (np.asarray(ss.features(c.sigma, c.mu)[0]) @ coeff).reshape(3, 3)
            eig, vectors = np.linalg.eigh(log_cov)
            weights = np.exp(eig - max(eig))
            center, radius = ss.predict(shape.moment_spec, c.sigma, c.mu)
            target = (vectors * (weights / weights.sum())) @ vectors.T * radius**2
            raw = pred["direct"].astype(np.float64)
            whitening = matrix_power(np.cov(raw, rowvar=False, bias=True), -.5)
            pred["covariance"] = (raw - raw.mean(0)) @ whitening @ matrix_power(target, .5) + center
            return reference, pred

        p5.evaluate_models(regions, predict, folder, {"seed": seed, "training": [c.key for c in cells],
                                                     "log_cov_coeff": coeff.tolist()})
    names = (*ARMS, "covariance")
    stats = checked(folder, seed, cells, regions, names)
    if seed == 88 and not (OUT / "anisotropy.json").exists():
        record("anisotropy", {z: {a: metric(stats, a, z) for a in names}
                              for z in (MU, INSIDE, "sigma_extrap", "corner")})
    return stats


def dp_pair(cells, regions, seed, *, calibration_study=False):
    import torch
    from fullscale.model import sample_two_param
    from fullscale.train import load_cell
    from scripts.dp_two_param import TwoParamCorrector, apply_corrector, train_corrector

    folder = OUT / (f"moments_dp{seed}" if calibration_study else f"dp{seed}")
    folder.mkdir(exist_ok=True)
    names = ("direct", "direct_two", "direct_dp")
    if calibration_study:
        names += ("calibrated", "calibrated_two", "dp_then_calibrated")
    else:
        names += ("shape", "shape_two", "shape_dp")
    if not (folder / "summary.json").is_file():
        pairs = {}
        if calibration_study:
            from fullscale.scale_shape import normalize, restore
            # Use the exact same train-only coefficients as the P5 control.
            spec = p5.model_for(cells, True, seed).moment_spec
        for arm in (("direct",) if calibration_study else ("direct", "shape")):
            mf = p5.model_for(cells, arm == "shape", seed)
            mf_path = p5.OUT / arm / f"seed{seed}" / "mf_two_param.pt"
            digest = hashlib.sha256(mf_path.read_bytes()).hexdigest()
            path = folder / f"{arm}_corrector.pt"
            if not path.is_file():
                print(f"KS_ARM: DP {arm} seed={seed}", flush=True)
                result = train_corrector(mf, cells, G.Config(device="cuda"), updates_per_cell=2000,
                                         batch=2000, alpha=1., blocks=2, residual_weight=1.,
                                         ot_refresh=10, lr=1e-4, seed=seed, probe_limit_ms=250.)
                model = result.pop("model")
                tmp = path.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "seed": seed, "mf_sha256": digest,
                            "architecture": model.architecture(), **result}, tmp)
                tmp.replace(path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["mf_sha256"] != digest or saved["seed"] != seed or saved["total_steps"] != 90000:
                raise ValueError("DP/MF pairing mismatch")
            dp = TwoParamCorrector().cuda().eval()
            dp.load_state_dict(saved["model"])
            pairs[arm] = mf, dp

        def predict(c):
            clouds = load_cell(c)["clouds"]
            source = torch.from_numpy(clouds["source"])
            pred = {}
            for arm, (mf, dp) in pairs.items():
                one = sample_two_param(mf, source, c.sigma, c.mu)
                pred[arm] = one.numpy()
                pred[arm+"_two"] = sample_two_param(mf, source, c.sigma, c.mu, steps=2).numpy()
                pred[arm+"_dp"] = apply_corrector(dp, one, c.sigma, c.mu)
            if calibration_study:
                for origin, name in zip(names[:3], names[3:]):
                    unit, _, _ = normalize(torch.from_numpy(pred[origin])[None])
                    pred[name] = restore(unit[0], spec, c.sigma, c.mu).numpy()
            return clouds["reference"], pred

        p5.evaluate_models(regions, predict, folder, {"seed": seed, "training": [c.key for c in cells],
                                                     "calibration_study": calibration_study})
    stats = checked(folder, seed, cells, regions, names)
    tag = "moments_dp_metrics" if calibration_study else "dp_metrics"
    record(f"{tag}_{seed}", {z: {a: metric(stats, a, z) for a in names}
                             for z in (MU, INSIDE, "sigma_extrap", "corner")})
    return stats


def run():
    import fcntl
    if not os.path.samestat(os.fstat(9), (p5.queue.exp.OUT.parent / ".research-wave.lock").stat()):
        raise RuntimeError("missing GPU lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    OUT.mkdir(parents=True, exist_ok=True)
    cells, regions = p5.manifest()
    reports = [checked(p5.OUT, 88, cells, regions, ARMS)]
    decision = decide(reports)
    record("pilot", decision)
    p5.queue.preflight()
    if decision["next"] == "paired_89_90":
        for seed in (89, 90):
            folder = OUT / f"seed{seed}"
            folder.mkdir(exist_ok=True)
            if not (folder / "summary.json").is_file():
                p5.run_seed(cells, regions, seed, folder)
            reports.append(checked(folder, seed, cells, regions, ARMS))
            record(f"paired_{seed}", {a: metric(reports[-1], a) for a in ARMS})
        decision = decide(reports)
        record("paired", decision)
    if decision["next"] == "covariance_diagnostic":
        covariance_diagnostic(cells, regions)
        record("finished", {"reason": "shape gate failed; covariance diagnostic recorded, no DP"})
        return
    dp = [dp_pair(cells, regions, 88)]
    if (metric(dp[0], "shape_dp") >= metric(dp[0], "shape") or
            metric(dp[0], "shape_dp", INSIDE) > 1.05 * metric(dp[0], "shape", INSIDE)):
        record("finished", {"reason": "DP pilot did not improve mu extrapolation within guardrail"})
        return
    for seed in (89, 90):
        dp.append(dp_pair(cells, regions, seed))
    record("finished", {"shape_dp_vs_direct_dp": p5.queue.compare(
        [metric(s, "shape_dp") for s in dp], [metric(s, "direct_dp") for s in dp])})


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use the Bitahub follow-up launcher")
    run()
