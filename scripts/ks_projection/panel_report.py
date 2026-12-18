"""Integrity checks and fixed-design summaries for locked paths, mesh and nested grids."""
from pathlib import Path
import sys
import numpy as np
from .physics import OUT,sha,read,write,export,log
from .panel import PANEL,PLAN,build,inputs,levels,public,tag,hash_array
from .score import SCORES,manifest as score_manifest,arms,DEEP
from .mesh_panel import DIR as MESH,manifest as mesh_manifest,arms as mesh_arms
from .metrics import cache,metrics
from .paired_statistics import by,mean,contrast,stack,common
REPORT = OUT/"tables"
PRIMARY = "p8d8"
CROSS = {"cross","axial_cross","tail99_cross"}
VALUES = ("path","path2","path99","paired","axial","cross","axial_cross","abs_dx","dx",
          "abs_dr","dr","lower","tail99","tail99_cross")


def verify_file(done,directory,c):
    name = c["key"]+".json"
    f = directory/name
    assert done is None or done["files"][name]==sha(f)
    return read(f)


def collect(limit=None):
    spec = read(PLAN)
    ph = sha(PLAN)
    assert spec==build() and score_manifest()==read(SCORES/"design.json")
    assert mesh_manifest()==read(MESH/"design.json")
    vs,vm = sha(SCORES/"design.json"),sha(MESH/"design.json")
    refs,scores,mesh = (read(PANEL/f"{name}_done.json") if limit is None else None
                        for name in ("refs","scores","mesh"))
    if limit is None:
        assert refs["protocol"]==scores["protocol"]==mesh["parent"]==ph
        assert scores["design"]==vs and mesh["protocol"]==vm
        assert len(refs["files"])==len(scores["files"])==216 and len(mesh["files"])==208
    cases = spec["cases"]
    metadata = {c["key"]:c for c in cases}
    nr,ns,nm = 0,0,0
    rows,refstats = [],[]
    nbound,maxgap = 0,0.
    for i,c in enumerate(cases[:limit]):
        paired = cases[i^1]
        assert paired["rep"]==(c["rep"]^1)
        assert all(c[k]==paired[k] for k in ("cell","n","dim","levels","profile","panel","magnitudes"))
        rec = verify_file(refs,PANEL/"clouds",c)
        oth = verify_file(refs,PANEL/"clouds",paired)
        assert rec["protocol"]==oth["protocol"]==ph
        score = verify_file(scores,SCORES,c)
        assert score["source"]==rec["sha256"] and score["other"]==oth["sha256"] and score["version"]==vs
        x,z = inputs(c)
        assert rec["initial"]==hash_array(x)
        cloud = PANEL/"clouds"/(c["key"]+".npz")
        assert sha(cloud)==rec["sha256"]
        index = {r["key"]:r for r in rec["rows"]}
        assert len(index)==len(c["levels"])*len(c["magnitudes"])
        temp = list(score["rows"])
        ns += len(temp)
        if mesh_arms(c):
            data = verify_file(mesh,MESH,c)
            assert data["source"]==rec["sha256"] and data["other"]==oth["sha256"] and data["protocol"]==vm
            assert len(data["rows"])==len(mesh_arms(c))*len(c["magnitudes"])
            temp += data["rows"]
            nm += len(data["rows"])
        ab = {(r["level"],r["pred_steps"],r["g"],r["method"]):r for r in temp}
        assert len(ab)==len(temp)
        need = set()
        with np.load(cloud) as f,np.load(PANEL/"clouds"/(paired["key"]+".npz")) as of:
            assert set(index)==set(f.files)
            for k,w in levels(c,z):
                for g in c["magnitudes"]:
                    nr += 1
                    refkey = tag(c,g,k)
                    record = index[refkey]
                    y = f[refkey]
                    assert y.dtype==np.float64 and y.shape==(c["n"],3) and np.isfinite(y).all()
                    assert hash_array(y)==record["cloud"] and hash_array(w)==record["noise"]
                    assert record["steps"]==k and record["g"]==g
                    expected = x[:,1:].mean(0)+np.sqrt(2*c["mu"]*c["T"]/k)*w[:,:,1:].sum(0).mean(0)
                    err = float(np.max(abs(expected-y[:,1:].mean(0))))
                    assert err<1e-10 and abs(record["imbalance"]-err)<1e-13
                    refstats.append(dict(**public(c),level=k,g=g,imbalance=err,seconds=record["seconds"]))
                    co = cache(y,c["dim"])
                    comp = cache(of[tag(paired,g,k)],c["dim"])
                    base = metrics(y,co,comp,c["dim"])
                    assert all(abs(ab[k,k,g,"reference"][key]-v)<1.e-11 for key,v in base.items())
                    matched = ("reference",)+arms(c,k)+(tuple(mesh_arms(c)) if k==c["steps"] else ())
                    need.update((k,k,g,s) for s in matched)
                    if k!=c["steps"]:
                        h = c["steps"]
                        need.update((k,h,g,s) for s in DEEP)
                        fixed = metrics(f[tag(c,g,h)],co,comp,c["dim"])
                        temp.append(dict(**public(c),level=k,pred_steps=h,g=g,
                                         method="reference",**fixed))
        assert need==set(ab)
        for r in temp:
            assert all(r[key]==v for key,v in public(c).items())
            assert r["g"] in c["magnitudes"]
            assert abs(r["path2"]-r["path"]**2)<1.e-11
            diff = max(r["lower"],r["axial"],np.sqrt(c["dim"])*r["paired"])-r["path"]
            nbound += 1
            maxgap = max(maxgap,float(diff))
            assert diff<1e-10
            if r["method"]=="reference" and r["level"]==r["pred_steps"]:
                assert r["path"]==0.
            view = "base" if r["level"]==c["steps"] else (
                    "refined" if r["level"]==r["pred_steps"] else "frozen")
            rows.append(dict(**r,view=view,abs_dx=abs(r["dx"]),abs_dr=abs(r["dr"])))
    if limit is None:
        assert nr==480 and len([r for r in rows if r["view"]=="base" and r["panel"]=="main"])==192*22
    audit = dict(protocol=ph,reference_runs=nr,score_rows=ns,mesh_rows=nm,
        reconstructed_frozen_references=len(rows)-ns-nm,bound_checks=nbound,
        max_violation=maxgap,max_transverse_imbalance=max(r["imbalance"] for r in refstats),
        metric="Common index path and exact equal-mass measures must satisfy "
               "max(center/radius lower bound, axial, sqrt(dim)*paired) <= W2 <= path. "
               "The full matching certificate is checked separately.")
    return rows,refstats,audit


def summarize(rows):
    means,cells,rates,deep = [],[],[],[]
    fields = "panel n view level pred_steps g"
    for keys,g in by(rows,fields).items():
        tag0 = common(fields,keys)
        allmethods = {k[0]:sub for k,sub in by(g,"method").items()}
        main = tag0["panel"]=="main" and tag0["view"]=="base"
        for name,sub in allmethods.items():
            s = dict(**tag0,method=name,paths=len(sub))
            for k in VALUES:
                y,_ = stack(sub,k)
                s[k] = float(y.mean())
            s["pooled_rms"] = np.sqrt(s["path2"])
            s["largest_path"] = max(item["path"] for item in sub)
            s["mesh_rebuilds_max"] = max(item.get("rebuilds",0) for item in sub)
            means.append(s)
            for (cell,),z in by(sub,"cell").items():
                cells.append(dict(**tag0,method=name,cell=cell,paths=len(z),sigma=z[0]["sigma"],
                        mu=z[0]["mu"],**{k:mean([v[k] for v in z]) for k in VALUES}))
        for name,ctrl in allmethods.items():
            if name==PRIMARY:
                continue
            outcomes = ("path","paired","axial","abs_dx","abs_dr","cross","axial_cross","tail99","tail99_cross") if main else (
                         "path","paired","cross","axial","abs_dx","abs_dr")
            if tag0["view"]=="base" and not main and name not in ("reference","rbm8","rbm128",
                         "rbm512","cart3","cubic32","cubic64","p32d8"):
                continue
            for metric in outcomes:
                if name=="reference" and metric not in CROSS:
                    continue
                q = contrast(allmethods[PRIMARY],ctrl,metric,paired_reps=metric in CROSS,ci=main)
                rates.append(dict(**tag0,candidate=PRIMARY,control=name,metric=metric,
                     cluster="two swapped paths" if metric in CROSS else "path",
                     role="primary" if main and name in ("rbm8","rbm128") and metric=="path"
                          else "supplemental",**q))
    base = [r for r in rows if r["view"]=="base" and r["panel"]=="main"]
    for threshold in (64,128):
        subset = {r["key"] for r in rows if r["level"]==threshold and r["panel"]=="main"}
        assert len(subset)==(16 if threshold==64 else 8)
        group = [r for r in rows if r["key"] in subset and r["level"]<=threshold and r["method"] in ("reference",)+DEEP]
        for key,items in by(group,"g level pred_steps method").items():
            deep.append(dict(finest=threshold,**common("g level pred_steps method",key),
                      cells=len(by(items,"cell")),paths=len(items),
                      **{v:mean([r[v] for r in items]) for v in VALUES}))
    # Paired sign change of *errors* only, not a pooled performance statement.
    paired = []
    for (name,),items in by(base,"method").items():
        groups = by(items,"g")
        for metric in ["path","paired","cross","abs_dx","abs_dr"]:
            if name=="reference" and metric!="cross":
                continue
            paired.append(dict(method=name,metric=metric,candidate_sign=-1,control_sign=1,
                    **contrast(groups[(-1,)],groups[(1,)],metric,paired_reps=metric in CROSS)))
    return {"panel_means":means,"panel_cells":cells,"panel_contrasts":rates,
            "panel_refinement":deep,"panel_paired_sign":paired}


def run():
    REPORT.mkdir(exist_ok=True)
    data,ref,audit = collect()
    tables = dict(panel_raw=data,panel_reference=ref,**summarize(data))
    files = {f"{s}.csv":export(REPORT/f"{s}.csv",items) for s,items in tables.items()}
    endpoints = [v for v in tables["panel_contrasts"] if v["role"]=="primary"]
    assert len(endpoints)==4 and all(v["total_clusters"]==96 for v in endpoints)
    write(REPORT/"panel_audit.json",dict(**audit,files=files,
        source={k:sha(PANEL/(k+"_done.json")) for k in ("refs","scores","mesh")},
        code={k:sha(Path(__file__).with_name(k+".py")) for k in ("panel_report","paired_statistics")},
        statistics="Cell means with equal fixed design weights; benefit = control minus projection. "
         "Relative benefit is 1 - ratio of means. Path clusters sampled independently within "
         "each fixed parameter cell. For cross-cloud comparisons both orientations of each "
         "i xor 1 pair form one cluster. 12000 stratified percentile bootstrap repetitions. "
         "Descriptive conditional uncertainty only. No grid sampling, draw-wise inference, "
         "multiplicity-adjusted significance or generalization guarantee.",
        note="Refinement finest=128 includes its own matched 32,64 data. Do not pool both "
             "finest subsets; the 128-cell set is nested in the 64-cell set."))
    log("PANEL AUDIT",audit)
    for r in endpoints:
        log("PRIMARY",r["g"],r["control"],r["candidate_mean"],r["control_mean"],r["relative"])


if __name__=="__main__":
    if len(sys.argv)>1:
        a,b,s = collect(int(sys.argv[1]))
        log("PARTIAL STRUCTURAL CHECK",len(a),len(b),s["max_violation"])
    else:
        run()
