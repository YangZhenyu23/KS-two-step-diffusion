"""Independent CPU-only integrity audit and fixed-design summary for refinement_v1.

Verifies protocol hashes, stored .npz archives, coarsened Brownian stream hashes,
centroid imbalance bounds, and recomputes every reported terminal metric against the
stored reference and prediction clouds. Writes tables/refinement_audit.json and CSVs.

Usage:
    python -B -m scripts.ks_projection.refinement_report          # full audit
    python -B -m scripts.ks_projection.refinement_report 2        # partial read-only check
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch

from .metrics import projected, projection_distance
from .paired_statistics import by, common, contrast, mean, stack
from .panel import hash_array
from .panel_report import REPORT
from .physics import export, input_cloud, log, read, sha, write
from .refinement import DIR, PLAN, arms, coarsen, design

METRICS = ("path", "axis", "sw", "fine_path", "fine_axis", "fine_sw", "dx", "fine_dx")
CONTROLS = ("rbm8", "rbm32", "rbm128", "p32d8", "a8full", "c7full")


def collect(limit: int | None = None):
    torch.set_num_threads(1)
    spec = read(PLAN)
    ph = sha(PLAN)
    assert spec == design(), "refinement_v1/design.json no longer matches refinement.design()"
    done = read(DIR / "done.json") if limit is None else None
    if done is not None:
        assert done["protocol"] == ph
        assert len(done["files"]) == 52, f"expected 52 files, got {len(done['files'])}"

    cases = [(c, g) for c in spec["cases"] for g in spec["signs"]]
    if limit is not None:
        cases = cases[:limit]

    raw_rows: list[dict] = []
    diag_rows: list[dict] = []
    max_metric_err = 0.0
    max_adj_err = 0.0
    max_bound_gap = -1.0
    max_imbalance = 0.0
    n_clouds = 0
    n_bound = 0

    for c, g in cases:
        suffix = "plus" if g > 0 else "minus"
        stem = f"{c['key']}_{suffix}"
        meta_path = DIR / f"{stem}.json"
        cloud_path = DIR / f"{stem}.npz"
        if done is not None:
            assert done["files"][meta_path.name] == sha(meta_path), stem
        rec = read(meta_path)
        assert rec["protocol"] == ph, stem
        assert rec["sha256"] == sha(cloud_path), stem

        x, z = input_cloud(c)
        assert rec["initial"] == hash_array(x), stem
        expected_methods = ["reference"] + arms(c)
        expected_levels = list(reversed(c["levels"]))

        diag_by_level = {d["level"]: d for d in rec["diagnostics"]}
        assert list(diag_by_level) == expected_levels, stem
        row_by_key = {(r["level"], r["method"]): r for r in rec["rows"]}
        assert len(row_by_key) == len(expected_levels) * len(expected_methods), stem

        with np.load(cloud_path) as f:
            expected_keys = {f"ref_{k}" for k in expected_levels}
            for k in expected_levels:
                for m in arms(c):
                    expected_keys.add(f"{m}_{k}")
            assert set(f.files) == expected_keys, stem

            fine_k = max(expected_levels)
            fine = f[f"ref_{fine_k}"]
            assert fine.dtype == np.float64 and fine.shape == (c["n"], 3) and np.isfinite(fine).all()
            sw_fine = projected(fine, 3)
            prev_ref = None

            for k in expected_levels:
                w = coarsen(z, k)
                d_info = diag_by_level[k]
                assert d_info["noise"] == hash_array(w), (stem, k)
                imb = float(d_info["centroid_imbalance"])
                assert imb < 1e-10, (stem, k, imb)
                max_imbalance = max(max_imbalance, imb)

                ref = f[f"ref_{k}"]
                assert ref.dtype == np.float64 and ref.shape == (c["n"], 3) and np.isfinite(ref).all()
                n_clouds += 1
                sw_ref = projected(ref, 3)

                if prev_ref is None:
                    assert d_info["adjacent"] is None
                    adj_val = None
                else:
                    adj_val = float(np.linalg.norm(ref - prev_ref) / math.sqrt(len(ref)))
                    adj_err = abs(adj_val - float(d_info["adjacent"]))
                    assert adj_err < 1e-13, (stem, k, adj_err)
                    max_adj_err = max(max_adj_err, adj_err)
                prev_ref = ref

                diag_rows.append(dict(
                    key=c["key"], panel=c["panel"], n=c["n"], rep=c["rep"], g=g,
                    level=k, centroid_imbalance=imb, adjacent=adj_val,
                ))

                for m in expected_methods:
                    y = ref if m == "reference" else f[f"{m}_{k}"]
                    if m != "reference":
                        assert y.dtype == np.float64 and y.shape == (c["n"], 3) and np.isfinite(y).all()
                        n_clouds += 1
                    row = row_by_key[(k, m)]
                    assert row["key"] == c["key"] and row["panel"] == c["panel"]
                    assert row["n"] == c["n"] and row["rep"] == c["rep"] and row["g"] == g

                    def calc(target, sw_target):
                        diff = y - target
                        path_v = float(np.sqrt((diff * diff).sum() / len(diff)))
                        axis_v = float(np.sqrt(np.mean((np.sort(y[:, 0]) - np.sort(target[:, 0])) ** 2)))
                        sw_v = float(projection_distance(projected(y, 3), sw_target, 3))
                        return path_v, axis_v, sw_v, float(diff[:, 0].mean())

                    pv, av, sv, dxv = calc(ref, sw_ref)
                    fpv, fav, fsv, fdxv = calc(fine, sw_fine)
                    recomp = dict(path=pv, axis=av, sw=sv, dx=dxv,
                                  fine_path=fpv, fine_axis=fav, fine_sw=fsv, fine_dx=fdxv)
                    for fld, val in recomp.items():
                        err = abs(val - float(row[fld]))
                        assert err < 1e-12, (stem, k, m, fld, err)
                        max_metric_err = max(max_metric_err, err)

                    gap = max(av, math.sqrt(3.0) * sv) - pv
                    fgap = max(fav, math.sqrt(3.0) * fsv) - fpv
                    assert gap < 1e-10 and fgap < 1e-10, (stem, k, m, gap, fgap)
                    max_bound_gap = max(max_bound_gap, gap, fgap)
                    n_bound += 2

                    raw_rows.append(dict(
                        **row, abs_dx=abs(dxv), abs_fine_dx=abs(fdxv),
                    ))

    audit = dict(
        protocol=ph,
        cases_checked=len(cases),
        clouds_checked=n_clouds,
        raw_rows=len(raw_rows),
        diagnostic_rows=len(diag_rows),
        bound_checks=n_bound,
        max_metric_recompute_error=max_metric_err,
        max_adjacent_recompute_error=max_adj_err,
        max_bound_gap=max_bound_gap,
        max_centroid_imbalance=max_imbalance,
    )
    return raw_rows, diag_rows, audit


def summarize(raw_rows: list[dict]):
    means: list[dict] = []
    contrasts: list[dict] = []
    rates: list[dict] = []

    fields = "panel n g level"
    for keys, group in sorted(by(raw_rows, fields).items()):
        tag0 = common(fields, keys)
        by_method = {k[0]: sub for k, sub in by(group, "method").items()}
        for method, sub in sorted(by_method.items()):
            rec = dict(**tag0, method=method, reps=len(sub))
            for fld in METRICS + ("abs_dx", "abs_fine_dx"):
                arr, _ = stack(sub, fld, cell="panel")
                rec[fld] = mean(arr)
                rec[f"{fld}_sd"] = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            if "weight" in sub[0]:
                rec["weight_mean"] = mean([r["weight"] for r in sub])
            if "weight_min" in sub[0]:
                rec["weight_min"] = float(min(r["weight_min"] for r in sub))
                rec["weight_max"] = float(max(r["weight_max"] for r in sub))
            means.append(rec)

        for ctrl in CONTROLS:
            if ctrl not in by_method:
                continue
            for method, sub in sorted(by_method.items()):
                if method in (ctrl, "reference"):
                    continue
                for fld in ("path", "fine_path"):
                    if fld == "path" and ctrl in ("a8full", "c7full") and method not in ("p32d8", "c7m32", "a8guard", "a8audit", "c7guard", "c7audit"):
                        continue
                    c_stat = contrast(sub, by_method[ctrl], fld, cell="panel")
                    contrasts.append(dict(
                        **tag0, method=method, control=ctrl, metric=fld, **c_stat,
                    ))

    # Empirical convergence order between consecutive levels for mean path and fine_path
    by_pm = by(means, "panel n g method")
    for keys, sub in sorted(by_pm.items()):
        tag0 = common("panel n g method", keys)
        ordered = sorted(sub, key=lambda r: r["level"])
        for a, b in zip(ordered[:-1], ordered[1:]):
            ratio = b["level"] / a["level"]
            for fld in ("path", "fine_path", "sw", "fine_sw"):
                va, vb = a[fld], b[fld]
                slope = math.log(va / vb) / math.log(ratio) if (va > 0 and vb > 0) else None
                rates.append(dict(
                    **tag0, level_from=a["level"], level_to=b["level"],
                    metric=fld, value_from=va, value_to=vb, empirical_order=slope,
                ))

    return dict(
        refinement_means=means,
        refinement_contrasts=contrasts,
        refinement_rates=rates,
    )


def run(limit: int | None = None):
    raw_rows, diag_rows, audit = collect(limit)
    if limit is not None:
        log("REFINEMENT PARTIAL CHECK", audit["cases_checked"], audit["raw_rows"],
            audit["max_metric_recompute_error"], audit["max_centroid_imbalance"])
        return
    assert audit["cases_checked"] == 52
    REPORT.mkdir(exist_ok=True)
    tables = dict(
        refinement_raw=raw_rows,
        refinement_diagnostics=diag_rows,
        **summarize(raw_rows),
    )
    files = {f"{name}.csv": export(REPORT / f"{name}.csv", items) for name, items in tables.items()}
    write(REPORT / "refinement_audit.json", dict(
        **audit,
        files=files,
        source=sha(DIR / "done.json"),
        code={k: sha(Path(__file__).with_name(f"{k}.py")) for k in ("refinement_report", "paired_statistics")},
        note="Fixed-N coupled time refinement audit. Panels with different N, geometries, or step grids "
             "are never pooled. Signs g=+1 and g=-1 are reported separately. Literal full-force projections "
             "(a8full, c7full) have zero batch variance and serve as finite-rank bias diagnostics only.",
    ))
    log("REFINEMENT AUDIT DONE", audit)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else None)
