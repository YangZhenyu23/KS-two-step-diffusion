"""Full 216-case independent CPU audit for panel_v1 (208 locked 3D + 8 2D planar addendum).

Preserves every integrity check and exact summary function of locked panel_report.py
without modifying any locked script. Explicitly documents the locked field.general_geometry
3D-Gram singularity for `cart3` on the 8 2D planar (z == 0) cases.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .mesh_panel import DIR as MESH, arms as mesh_arms, manifest as mesh_manifest
from .metrics import cache, metrics
from .panel import PANEL, PLAN, build, hash_array, inputs, levels, public, tag
from .panel_report import DEEP, REPORT, summarize, verify_file
from .physics import export, log, read, sha, write
from .score import SCORES, arms, manifest as score_manifest
from .score_3d_remaining import ADDENDUM


def collect_all():
    spec = read(PLAN)
    ph = sha(PLAN)
    assert spec == build() and score_manifest() == read(SCORES / "design.json")
    assert mesh_manifest() == read(MESH / "design.json")
    vs, vm = sha(SCORES / "design.json"), sha(MESH / "design.json")

    refs = read(PANEL / "refs_done.json")
    scores_3d = read(PANEL / "scores_3d_done.json")
    planar_done = read(ADDENDUM / "done.json")
    mesh = read(PANEL / "mesh_done.json")

    assert refs["protocol"] == scores_3d["protocol"] == planar_done["protocol"] == mesh["parent"] == ph
    assert scores_3d["design"] == planar_done["design"] == vs and mesh["protocol"] == vm
    assert len(refs["files"]) == 216 and len(scores_3d["files"]) == 208
    assert len(planar_done["files"]) == 8 and len(mesh["files"]) == 208

    cases = spec["cases"]
    nr, ns_3d, ns_2d, nm = 0, 0, 0, 0
    rows, refstats = [], []
    nbound, maxgap = 0, 0.0

    for i, c in enumerate(cases):
        paired = cases[i ^ 1]
        assert paired["rep"] == (c["rep"] ^ 1)
        assert all(c[k] == paired[k] for k in ("cell", "n", "dim", "levels", "profile", "panel", "magnitudes"))
        rec = verify_file(refs, PANEL / "clouds", c)
        oth = verify_file(refs, PANEL / "clouds", paired)
        assert rec["protocol"] == oth["protocol"] == ph

        is_planar = c["dim"] == 2
        if is_planar:
            score = verify_file(planar_done, ADDENDUM, c)
            assert score["skipped_locked_arms"] == ["cart3"]
        else:
            score = verify_file(scores_3d, SCORES, c)
        assert score["source"] == rec["sha256"] and score["other"] == oth["sha256"] and score["version"] == vs

        x, z = inputs(c)
        assert rec["initial"] == hash_array(x)
        cloud = PANEL / "clouds" / f"{c['key']}.npz"
        assert sha(cloud) == rec["sha256"]
        index = {r["key"]: r for r in rec["rows"]}
        assert len(index) == len(c["levels"]) * len(c["magnitudes"])

        temp = list(score["rows"])
        if is_planar:
            ns_2d += len(temp)
        else:
            ns_3d += len(temp)

        if mesh_arms(c):
            data = verify_file(mesh, MESH, c)
            assert data["source"] == rec["sha256"] and data["other"] == oth["sha256"] and data["protocol"] == vm
            assert len(data["rows"]) == len(mesh_arms(c)) * len(c["magnitudes"])
            temp += data["rows"]
            nm += len(data["rows"])

        ab = {(r["level"], r["pred_steps"], r["g"], r["method"]): r for r in temp}
        assert len(ab) == len(temp)
        need = set()
        with np.load(cloud) as f, np.load(PANEL / "clouds" / f"{paired['key']}.npz") as of:
            assert set(index) == set(f.files)
            for k, w in levels(c, z):
                for g in c["magnitudes"]:
                    nr += 1
                    refkey = tag(c, g, k)
                    record = index[refkey]
                    y = f[refkey]
                    assert y.dtype == np.float64 and y.shape == (c["n"], 3) and np.isfinite(y).all()
                    assert hash_array(y) == record["cloud"] and hash_array(w) == record["noise"]
                    assert record["steps"] == k and record["g"] == g
                    expected = x[:, 1:].mean(0) + np.sqrt(2 * c["mu"] * c["T"] / k) * w[:, :, 1:].sum(0).mean(0)
                    err = float(np.max(abs(expected - y[:, 1:].mean(0))))
                    assert err < 1e-10 and abs(record["imbalance"] - err) < 1e-13
                    refstats.append(dict(**public(c), level=k, g=g, imbalance=err, seconds=record["seconds"]))
                    co = cache(y, c["dim"])
                    comp = cache(of[tag(paired, g, k)], c["dim"])
                    base = metrics(y, co, comp, c["dim"])
                    assert all(abs(ab[k, k, g, "reference"][key] - v) < 1e-11 for key, v in base.items())
                    case_arms = tuple("cart3_2d" if (is_planar and a == "cart3") else a for a in arms(c, k))
                    matched = ("reference",) + case_arms + (tuple(mesh_arms(c)) if k == c["steps"] else ())
                    need.update((k, k, g, s) for s in matched)
                    if k != c["steps"]:
                        h = c["steps"]
                        need.update((k, h, g, s) for s in DEEP)
                        fixed = metrics(f[tag(c, g, h)], co, comp, c["dim"])
                        temp.append(dict(**public(c), level=k, pred_steps=h, g=g,
                                         method="reference", **fixed))
        assert need == set(ab), f"{c['key']}: diff={need ^ set(ab)}"
        for r in temp:
            assert all(r[key] == v for key, v in public(c).items())
            assert r["g"] in c["magnitudes"]
            assert abs(r["path2"] - r["path"] ** 2) < 1e-11
            diff = max(r["lower"], r["axial"], np.sqrt(c["dim"]) * r["paired"]) - r["path"]
            nbound += 1
            maxgap = max(maxgap, float(diff))
            assert diff < 1e-10
            if r["method"] == "reference" and r["level"] == r["pred_steps"]:
                assert r["path"] == 0.0
            view = "base" if r["level"] == c["steps"] else (
                "refined" if r["level"] == r["pred_steps"] else "frozen")
            rows.append(dict(**r, view=view, abs_dx=abs(r["dx"]), abs_dr=abs(r["dr"])))
        if (i + 1) % 36 == 0:
            log("PANEL AUDIT", i + 1, nr, nbound)

    assert nr == 480 and len([r for r in rows if r["view"] == "base" and r["panel"] == "main"]) == 192 * 22
    audit = dict(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        protocol=ph,
        reference_runs=nr,
        locked_3d_cases=208,
        planar_addendum_cases=8,
        locked_3d_score_rows=ns_3d,
        planar_addendum_score_rows=ns_2d,
        mesh_rows=nm,
        reconstructed_frozen_references=len(rows) - ns_3d - ns_2d - nm,
        bound_checks=nbound,
        max_violation=maxgap,
        max_transverse_imbalance=max(r["imbalance"] for r in refstats),
        upstream_defect_note=(
            "Locked score.py crashed with AssertionError (NaN) on v148 (planar, dim=2) inside "
            "locked field.general_geometry because 3D Chebyshev basis evaluated at z==0 has zero "
            "and collinear columns, making Gram singular under reg=0 in torch.linalg.solve_ex. "
            "All 208 3D cases (including all 96 main + 24 size cases) were scored with untouched "
            "locked score.evaluate; the 8 planar cases were scored separately in planar_addendum/ "
            "with all 9 valid locked arms plus diagnostic cart3_2d. Zero locked files were altered."
        ),
        metric="Common index path and exact equal-mass measures must satisfy "
               "max(center/radius lower bound, axial, sqrt(dim)*paired) <= W2 <= path. "
               "The full matching certificate is checked separately.",
    )
    return rows, refstats, audit


def run() -> None:
    REPORT.mkdir(exist_ok=True)
    data, ref, audit = collect_all()
    tables = dict(panel_raw=data, panel_reference=ref, **summarize(data))
    files = {f"{s}.csv": export(REPORT / f"{s}.csv", items) for s, items in tables.items()}
    endpoints = [v for v in tables["panel_contrasts"] if v["role"] == "primary"]
    assert len(endpoints) == 4 and all(v["total_clusters"] == 96 for v in endpoints)
    write(REPORT / "panel_audit_extended.json", dict(
        **audit,
        files=files,
        source={
            "refs": sha(PANEL / "refs_done.json"),
            "scores_3d": sha(PANEL / "scores_3d_done.json"),
            "planar_addendum": sha(ADDENDUM / "done.json"),
            "mesh": sha(PANEL / "mesh_done.json"),
        },
        code={
            k: sha(Path(__file__).with_name(f"{k}.py"))
            for k in ("panel_audit_extended", "score_3d_remaining", "panel_report", "paired_statistics")
        },
        statistics="Identical to locked panel_report.summarize: cell means with equal fixed design "
                   "weights; benefit = control - projection; relative = 1 - ratio of means; "
                   "12000 stratified percentile bootstrap resamples within fixed cells.",
    ))
    log("PANEL EXTENDED AUDIT DONE", audit["reference_runs"], audit["bound_checks"], audit["max_violation"])
    for r in endpoints:
        log("PRIMARY", r["g"], r["control"], round(r["candidate_mean"], 6),
            round(r["control_mean"], 6), round(r["relative"], 6))


if __name__ == "__main__":
    run()
