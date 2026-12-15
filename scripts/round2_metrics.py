"""Frozen design and analysis for the second KS extrapolation experiment."""
from collections import Counter, defaultdict
from itertools import product
import math

import numpy as np

from scripts import cloud_overnight as old

SIGMAS = (35., 85., 135., 165., 185., 215.)
MUS = (.35, 1.15, 3.35, 5.3, 8.3, 14.2)
MF = (*old.MF_ARMS, "center_only", "radius_only", "log_ridge")
DP = ("direct_dp", "dp_then_calibrated", "unit_dp", "unit_dp_renorm")
EXACT = (*old.MF_ARMS, "log_ridge", "dp_then_calibrated", "unit_dp_renorm")


def design():
    used = {(c.sigma, c.mu) for c in old.full_grid()}
    for previous in (old.confirm.probes(), old.blind_design(), old.boundary_design(), old.transfer_design()):
        used.update((p["sigma"], p["mu"]) for p in previous)
    rows = []
    for i, (s, m) in enumerate(product(SIGMAS, MUS)):
        if (s, m) in used:
            raise ValueError("round2 overlaps a previous parameter pair")
        used.add((s, m))
        zone = int(s > 150) + 2 * int(m > old.confirm.TRAIN_MU_MAX)
        rows.append(dict(key=f"r2_{i:02d}", sigma=s, mu=m, region=old.ZONES_4[zone],
                         initial=[2000001+2*i, 2000002+2*i], noise=[3000001+2*i, 3000002+2*i]))
    if Counter(r["region"] for r in rows) != {zone: 9 for zone in old.ZONES_4}:
        raise ValueError("expected 9 new points per region")
    return rows


def basis(sigma, mu):
    s, m = math.log10(sigma), math.log10(mu)
    return np.array([1., s, m, s*s, s*m, m*m])


def fit_plain(cells, centers, radii):
    """Same 6 x 4 coefficients, penalty and training targets except no radius prior."""
    if len(cells) != 45 or len({c.key for c in cells}) != 45 or np.any(radii <= 0):
        raise ValueError("need the 45 unique training cells with positive radii")
    x = np.stack([basis(c.sigma, c.mu) for c in cells])
    y = np.column_stack((centers, np.log(radii.astype(np.float64))))
    if y.shape != (45, 4) or not np.isfinite(y).all():
        raise ValueError("invalid training moments")
    return np.linalg.solve(x.T @ x + 1e-3 * np.diag([0, 1, 1, 1, 1, 1]), x.T @ y)


def summarize(rows):
    """Collapse replicas within each cell before ranking the tail, never pool seeds."""
    groups = defaultdict(list)
    for r in rows:
        for zone in [r["region"], "all"] + ([] if r["region"] == "interpolation" else ["external"]):
            groups[r["model"], zone, r["seed"], r["key"]].append(r)
    by_seed = defaultdict(list)
    for (model, zone, seed, _), group in groups.items():
        by_seed[model, zone, seed].append([
            np.mean([r[k] for r in group]) for k in
            ("w2", "center_sq", "scale_sq", "shape_sq", "unit_shape_w2")
        ])
    result = {}
    for (model, zone, seed), values in by_seed.items():
        w, center, scale, shape, unit = np.array(values).T
        tail = math.ceil(len(w)/10)
        total = float((center + scale + shape).sum())
        data = dict(n_cells=len(w), w2=float(w.mean()), p90=float(np.quantile(w, .9)),
                    worst10=float(np.sort(w)[-tail:].mean()), radius_rmse=math.sqrt(scale.mean()),
                    unit_shape_w2=float(unit.mean()))
        for name, v in (("center", center), ("scale", scale), ("shape", shape)):
            data[name+"_sq"] = float(v.mean())
            data[name+"_share"] = float(v.sum()/total) if total else 0.
        result.setdefault(model, {}).setdefault(zone, {})[str(seed)] = data
    return result


def compare(stats, baseline, candidate, zone, metric="w2"):
    b, c = stats[baseline][zone], stats[candidate][zone]
    seeds = sorted(set(b) & set(c))
    if len(seeds) < 2 or any(b[s]["n_cells"] != c[s]["n_cells"] for s in seeds):
        raise ValueError("unmatched samples")
    x, y = (np.array([scores[s][metric] for s in seeds]) for scores in (b, c))
    delta = x-y
    return dict(seeds=seeds, baseline=float(x.mean()), candidate=float(y.mean()),
                gain=float(1-y.mean()/x.mean()) if x.mean() else None,
                delta=float(delta.mean()), paired_deltas=delta.tolist(),
                paired_2se=float(2*delta.std(ddof=1)/math.sqrt(len(seeds))),
                wins=int((delta > 0).sum()))


def overview(stats):
    pairs = [("direct", name) for name in stats if name != "direct"]
    pairs += [("direct_two", "calibrated_two"), ("calibrated", "calibrated_two"),
              ("log_ridge", "calibrated"), ("calibrated_two", "dp_then_calibrated"),
              ("calibrated_two", "unit_dp_renorm"), ("calibrated_two", "unit_dp")]
    return {f"{c}_vs_{b}": {z: compare(stats, b, c, z) for z in stats[c]}
            for b, c in pairs if b in stats and c in stats}


def regional_test(rows):
    """Predeclared contrast: gain on shear-only vs dual extrapolation."""
    expected = {(r["key"], r["region"], r["sigma"], r["mu"], seed, rep, arm)
                for r in design() for seed, rep, arm in product(old.SEEDS_5, (0, 1), ("direct", "calibrated"))}
    selected = [r for r in rows if r["model"] in ("direct", "calibrated")]
    for r in selected:
        item = tuple(r[k] for k in ("key", "region", "sigma", "mu", "seed", "rep", "model"))
        if item not in expected or not math.isfinite(r["w2"]) or r["w2"] <= 0:
            raise ValueError(f"invalid or duplicate observation: {item}")
        expected.remove(item)
    if expected:
        raise ValueError(f"missing {len(expected)} observations")

    def contrast(group):
        def improvement(zone):
            b, c = [float(np.mean([r["w2"] for r in group if r["region"] == zone
                                   and r["model"] == arm])) for arm in ("direct", "calibrated")]
            return np.array([1-c/b, b-c])
        return (improvement("sigma_extrap") - improvement("corner")).tolist()

    overall = contrast(selected)
    reps = [contrast([r for r in selected if r["rep"] == rep]) for rep in (0, 1)]
    seeds = [contrast([r for r in selected if r["seed"] == seed]) for seed in old.SEEDS_5]
    d = np.array(seeds)[:, 0]
    threshold = float(2*d.std(ddof=1)/math.sqrt(len(d)))
    return dict(columns=["relative_gain_difference", "absolute_improvement_difference"],
                pooled=overall, by_rep=reps, by_seed=seeds,
                by_sigma={str(s): contrast([r for r in selected if r["sigma"] == s])
                          for s in SIGMAS if s > 150},
                paired_mean=float(d.mean()), paired_2se=threshold,
                supported=bool(min(x[0] for x in reps) > 0 and d.mean() > threshold
                               and min(overall) > 0))
