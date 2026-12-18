"""Audit the two producer manifests, summarize paired scores and export tables."""
from pathlib import Path
import csv
import hashlib
import itertools
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.jcp_paired_refs import (ARMS, N, OUT, ROOT, SEEDS, checkpoint, read, sha,
                                     write, base)
from scripts.jcp_paired_scores import LEVELS, moments

PAIRS = [("B16", "A16"), ("B4", "A4"), ("B16", "A4"), ("A16", "A4"),
         ("P9", "A16"), ("B16", "P9"), ("B4", "B16"), ("R4", "A4"),
         ("R16", "A4"), ("R16", "A16"), ("R16", "B16"),
         *(("MF", a) for a in ARMS if a != "MF")]


def export(name, rows):
    path = OUT/name
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        fields = list(dict.fromkeys(key for r in rows for key in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    return sha(path)


def avg(x):
    return float(np.mean(x))


def col(rows, key):
    return np.array([r[key] for r in rows])


def paired(before, after):
    """Axes are physical condition, repeat, model seed (draws already averaged)."""
    def gain(x, y):
        return 100 * (1 - y/x)
    diff = before - after
    seeds = diff.mean(axis=(0, 1))
    per_seed = gain(before.mean(axis=(0, 1)), after.mean(axis=(0, 1)))
    reps = diff.mean(axis=(0, 2))
    conditions = diff.mean(axis=(1, 2))
    return dict(baseline=avg(before), alternative=avg(after), delta=avg(diff),
                gain_pct=gain(avg(before), avg(after)), paired_2se=2*seeds.std(ddof=1)/np.sqrt(5),
                seed_wins=int(sum(seeds > 0)), condition_wins=int(sum(conditions > 0)),
                path_wins=int(sum(diff.mean(axis=2).ravel() > 0)), rep_wins=int(sum(reps > 0)),
                **{f"gain_s{s}":g for s, g in zip(SEEDS, per_seed)},
                **{f"delta_s{s}":g for s, g in zip(SEEDS, seeds)},
                delta_rep0=reps[0], delta_rep1=reps[1])


def tables(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault((r["region"],r["level"],r["metric"],r["arm"]),[]).append(r)
    result, comparisons, points = [], [], []
    for (region, level, metric) in itertools.product(("shear","joint"), LEVELS, ("particle","hist16")):
        label = dict(region=region, level=level, metric=metric)
        mats = {}
        for arm in ARMS:
            g = sorted(grouped[region,level,metric,arm],
                       key=lambda r:(r["sigma"],r["mu"],r["rep"],r["seed"],r["draw"]))
            w = col(g, "w2").reshape(6,2,5,3 if metric=="particle" else 1).mean(axis=3)
            mats[arm] = w
            line = dict(**label, arm=arm, w2=avg(w), gain_vs_MF_pct=100*(1-avg(w)/avg(mats["MF"])),
                        **{f"w2_s{s}":v for s,v in zip(SEEDS,w.mean(axis=(0,1)))})
            if metric == "particle":
                line.update(floor=avg(col(g,"floor")), center_mse=avg(col(g,"center_sq")),
                            opt_scale_mse=avg(col(g,"opt_scale_sq")))
            else:
                line.update(axial_rmse=np.sqrt(avg(col(g,"dx")**2)), axial_bias=avg(col(g,"dx")),
                            radius_rmse=np.sqrt(avg(col(g,"dr")**2)),
                            center_rmse=np.sqrt(avg(col(g,"center_sq"))),
                            q99_mae=avg(col(g,"q99_abs")))
            result.append(line)
        pairs = sorted({(r["sigma"],r["mu"]) for r in g})
        assert len(pairs)==6
        for i,(s,m) in enumerate(pairs):
            points.append(dict(**label,sigma=s,mu=m,**{a:avg(v[i]) for a,v in mats.items()}))
        for b,a in PAIRS:
            comparisons.append(dict(**label, before=b, after=a, **paired(mats[b],mats[a])))
    return result, comparisons, points


def verify_case(case, protocol, version):
    key = case["key"]
    meta = {k:case[k] for k in ("key","sigma","mu","region","rep")}
    path = OUT/"clouds"/(key+".npz")
    info = read(path.with_suffix(".json"))
    data = read(OUT/"scores"/(key+".json"))
    assert info["protocol"] == data["protocol"] == protocol
    assert info["sha256"] == data["source"] == sha(path)
    assert data["version"] == version and data["key"] == info["key"] == key
    assert len(data["rows"]) == 320 and data["solves"] == 112
    assert data["max_gap"] < 1e-8 and data["max_mass_error"] < 1e-9
    assert len(data["direct_checks"]) == 2 and max(data["direct_checks"]) < 2e-5
    assert {tuple(r[k] for k in ("seed","level","arm","draw")) for r in data["rows"]} == set(
        itertools.product(SEEDS,LEVELS,ARMS,(-1,0,1,2)))
    with np.load(path, allow_pickle=False) as f:
        clouds = {k:f[k] for k in f.files}
    for k,x in clouds.items():
        assert x.shape == (N,3) and x.dtype == np.float32 and np.isfinite(x).all()
        assert hashlib.sha256(x.tobytes()).hexdigest() == info["hashes"][k]
    c4,r4 = moments(clouds["ref4"])
    c16,r16 = moments(clouds["ref16"])
    np.testing.assert_allclose(c4[1:],c16[1:],rtol=0,atol=2e-6)
    detail = []
    for row in data["rows"]:
        assert np.isfinite(list(v for v in row.values() if not isinstance(v,str))).all()
        assert row["w2"] >= 0
        if row["draw"] >= 0:
            assert abs(row["w2"]**2-row["center_sq"]-row["opt_scale_sq"]-row["floor"]**2) < 1e-10
        else:
            c,r = (c4,r4) if row["level"]==4 else (c16,r16)
            m,t = moments(clouds["mf"+str(row["seed"])])
            targets = case["targets_xyzr"]
            if row["arm"] in targets:
                target = targets[row["arm"]]
                m,t = np.array(target[:3]),target[3]
            elif row["arm"] in ("R4","R16"):
                t = targets["B"+row["arm"][1:]][3]
            np.testing.assert_allclose([m[0]-c[0],t-r],[row["dx"],row["dr"]],atol=1e-10,rtol=0)
        detail.append(dict(**meta, metric="hist16" if row["draw"]==-1 else "particle", **row))
    state = dict(**meta,c4_x=c4[0],c16_x=c16[0],shift=c16[0]-c4[0],r4=r4,r16=r16,
                 seconds4=info["seconds"]["4"],seconds16=info["seconds"]["16"],
                 cpu_seconds_elapsed=data["seconds"],max_gap=data["max_gap"],
                 max_mass_error=data["max_mass_error"],max_check=max(data["direct_checks"]),
                 solves=data["solves"])
    return detail,state


def main():
    spec = read(OUT/"plan.json")
    protocol = sha(OUT/"plan.json")
    generator = read(OUT/"references_done.json")
    scoring = read(OUT/"scores_done.json")
    assert generator["protocol"] == scoring["protocol"] == protocol
    assert scoring["version"] == sha(ROOT/"scripts/jcp_paired_scores.py")
    assert all(sha(ROOT/k)==v for k,v in spec["code"].items())
    assert all(sha(checkpoint(s))==spec["weights"][str(s)] for s in SEEDS)
    assert spec["training_sha256"] == sha(base.ROOT/"round6_v1/training_moments.csv")
    rows, states = [], []
    for case in spec["cases"]:
        k = case["key"]
        assert generator["files"][k] == sha(OUT/"clouds"/(k+".json"))
        assert scoring["files"][k] == sha(OUT/"scores"/(k+".json"))
        group, state = verify_case(case,protocol,scoring["version"])
        rows.extend(group)
        states.append(state)
    assert len(rows)==7680 and len(states)==24
    agg, paired_table, by_point = tables(rows)
    files = {name:export(name,table) for name,table in (
        ("detail.csv",rows),("regional.csv",agg),("paired.csv",paired_table),
        ("conditions.csv",by_point),("references.csv",states))}
    audit = dict(protocol=protocol, files=files, rows=len(rows), cases=len(states),
                 report_script=sha(Path(__file__)), solves=int(sum(col(states,"solves"))),
                 max_gap=max(col(states,"max_gap")), max_mass_error=max(col(states,"max_mass_error")),
                 max_direct_check=max(col(states,"max_check")),
                 simulation_seconds=float(sum(col(states,"seconds4")+col(states,"seconds16"))),
                 scoring_seconds=float(sum(col(states,"cpu_seconds_elapsed"))))
    write(OUT/"audit.json",audit)
    print(audit)
    for g in agg:
        print(g["region"],g["level"],g["metric"],g["arm"],round(g["w2"],6),
              round(g["gain_vs_MF_pct"],3))


if __name__ == "__main__":
    main()
