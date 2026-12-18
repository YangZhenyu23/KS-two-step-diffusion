"""Audit independent, paired path and projected scores. No refitting or selection."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_response_blind import (FOLDER,WORK,OUT,PROTOCOL,ROOT,MODES,read,write,sha,
                                         responses,input_data,summarize_one,refined,response)
from scripts.jcp_verify_report import pack


def export(name,rows):
    path = FOLDER/(name+".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    return sha(path)


def check_examples(c,dataset,spec,expected):
    x,z = input_data(c,spec)
    p,corrections = responses(c,x,z,spec)
    for g in c["magnitudes"]:
        h = c["h"]
        for k in ([32,64] if c["deep"] and abs(g)==1 else [32]):
            if k==64:
                pf,d = response(x,c["sigma"],c["mu"],refined(z,c["bridge"]),
                                np.asarray(spec["models"]["tangent"]["coef"]))
                pred = dict(free=pf,tangent=pf+g*d)
            else:
                pred = {"free":p,**{key:p+g*h*d for key,d in corrections.items()}}
            other = "c%03d"%(int(c["key"][1:])^1)
            scored = summarize_one(pred,dataset[f"{c['key']}_{g}_{k}"].astype(float),
                                    dataset[f"{other}_{g}_{k}"].astype(float))
            for row in scored:
                e = expected[c["key"],g,k,row["model"]]
                for f,v in row.items():
                    if f!="model":
                        assert abs(e[f]-v)<1e-10


def verify():
    spec = read(PROTOCOL)
    ph = sha(PROTOCOL)
    done = read(FOLDER/"done.json")
    assert done["protocol"]==ph and max(done["rbm_full"])<1e-6
    assert all(sha(ROOT/k)==v for k,v in spec["code"].items())
    assert spec["pilot"]==sha(WORK/"models.json")
    assert spec["parent"]==sha(OUT/"protocol.json")
    assert len(done["files"])==24 and len(spec["cases"])==48
    cases = {c["key"]:c for c in spec["cases"]}
    expected = {(c["key"],g,32,m) for c in cases.values() for g in c["magnitudes"]
                for m in ("reference",*MODES)}
    expected.update((c["key"],g,64,m) for c in cases.values() if c["deep"]
                    for g in (1,-1) for m in ("reference","free32","tangent32","free","tangent"))
    result = {}
    times = []
    for name,digest in done["files"].items():
        marker = FOLDER/name
        assert sha(marker)==digest
        rec = read(marker)
        assert rec["protocol"]==ph and rec["sha256"]==sha(marker.with_suffix(".npz"))
        times.extend(rec["ref_seconds"])
        keys = set()
        for r in rec["rows"]:
            key = (r["key"],r["g"],r["level"],r["model"])
            expected.remove(key)
            keys.add(key[0])
            c = cases[key[0]]
            assert all(c[f]==r[f] for f in ("cell","sigma","mu","h","rep"))
            assert 0<=r["mean_vector"]<=r["path"]+1e-10 and 0<=r["xpaired"]<=r["path"]+1e-10
            if key[3]=="reference":
                assert r["path"]==r["xpaired"]==0
            result[key] = r
        assert len(keys)==2
        with np.load(marker.with_suffix(".npz")) as dataset:
            assert len(dataset.files)==len(rec["ref_seconds"])
            for key in dataset.files:
                assert dataset[key].shape==(spec["N"],3) and np.isfinite(dataset[key]).all()
            first = cases[min(keys)]
            if first["rep"]==0:
                check_examples(first,dataset,spec,result)
    assert not expected and len(result)==1360 and len(times)==176
    return list(result.values()),times


def means(rows,keys):
    return {k:float(np.mean([r[k] for r in rows])) for k in keys}


def aggregate(detail):
    groups = defaultdict(list)
    for r in detail:
        groups["grid" if r["h"]==1 else "time",r["h"],r["g"],r["level"],r["model"]].append(r)
        if r["h"]==1 and r["cell"] in (4,7) and abs(r["g"])==1:
            groups["deep",1,r["g"],r["level"],r["model"]].append(r)
    # 64-step results are a strict subset. Do not label them as the full grid.
    regional,percell,comparisons = [],[],[]
    metrics = ("path","mean_vector","xpaired","qcross","xcross")
    for scope,h,g,k in sorted({a[:4] for a in groups}):
        if scope=="grid" and k==64:
            continue
        counts = 8 if scope=="grid" else 2
        common = dict(scope=scope,h=h,g=g,level=k,n_points=counts)
        mats = {}
        for name in (("reference",*MODES) if k==32 else ("reference","free32","tangent32","free","tangent")):
            rows = sorted(groups[scope,h,g,k,name],key=lambda r:(r["cell"],r["rep"]))
            assert len(rows)==counts*4
            centers = means(rows,metrics)
            regional.append(dict(**common,model=name,**centers,dx=np.mean([r["dx"] for r in rows])))
            for i in range(counts):
                block = rows[i*4:i*4+4]
                assert len({r["cell"] for r in block})==1
                percell.append(dict(**common,model=name,sigma=block[0]["sigma"],mu=block[0]["mu"],
                                    **means(block,metrics)))
            for field in metrics:
                mats[name,field] = np.array([r[field] for r in rows]).reshape(counts,4)
        for before in (("free","frozen4","endpoint","rbm32","small","no_advection","reference") if k==32
                       else ("free","free32","tangent32","reference")):
            for field in ("path","qcross","xpaired","xcross"):
                if before=="reference" and field not in ("qcross","xcross"):
                    continue
                diff = mats[before,field]-mats["tangent",field]
                b,a = mats[before,field],mats["tangent",field]
                ratios = 100*(1-a.mean(axis=1)/b.mean(axis=1))
                line = dict(**common,metric=field,before=before,after="tangent",
                            baseline=b.mean(),candidate=a.mean(),delta=diff.mean(),
                            gain_pct=100*(1-a.mean()/b.mean()),worst_cell=ratios.min(),
                            best_cell=ratios.max(),cell_wins=int(sum(diff.mean(axis=1)>0)))
                if field in ("path","xpaired"):
                    line.update(path_wins=int(np.sum(diff>0)))
                else:
                    # The two directions of each replicate pair reuse both reference clouds.
                    line.update(pair_wins=int(np.sum(diff.reshape(counts,2,2).mean(axis=2)>0)))
                comparisons.append(line)
    return regional,comparisons,percell


def reuse():
    folder = WORK/"reuse"
    files = read(folder/"done.json")
    assert files["version"]==sha(ROOT/"scripts/jcp_verify_paths.py")
    assert len(files["files"])==48
    spec = read(OUT/"protocol.json")
    rows = []
    for sign in ("plus","minus"):
        for i,c in enumerate(spec["cases"]):
            key = sign+"_"+c["key"]+".json"
            assert sha(folder/key)==files["files"][key]
            r = read(folder/key)
            assert r["source"]==[sha(OUT/sign/(spec["cases"][j]["key"]+".npz")) for j in (i,i^1)]
            assert r["protocol"]==sha(OUT/"protocol.json") and r["models"]==sha(WORK/"models.json")
            rows.extend(r["rows"])
    assert len(rows)==240
    by = defaultdict(list)
    for r in rows:
        by[r["sign"],r["region"],r["name"]].append(r)
    agg = [dict(sign=s,region=reg,model=name,**means(rs,("path","dx","qcross","xcross","xpaired")))
           for (s,reg,name),rs in sorted(by.items())]
    return rows,agg


def main():
    detail,times = verify()
    agg,comp,cells = aggregate(detail)
    old,old_summary = reuse()
    files = {name+".csv":export(name,data) for name,data in (
        ("detail",detail),("regional",agg),("paired",comp),("conditions",cells),
        ("reuse",old),("reuse_regional",old_summary))}
    audit = dict(protocol=sha(PROTOCOL),report_script=sha(Path(__file__)),files=files,
                 n_ref=len(times),seconds_ref=sum(times),n_scores=len(detail),n_reuse=len(old))
    write(FOLDER/"audit.json",audit)
    print(audit)
    for r in comp:
        if r["scope"]=="grid" and r["metric"]=="path":
            print(r["g"],r["before"],round(r["baseline"],6),round(r["candidate"],6),
                  round(r["gain_pct"],2),r["cell_wins"],r["path_wins"])


if __name__=="__main__":
    main()
