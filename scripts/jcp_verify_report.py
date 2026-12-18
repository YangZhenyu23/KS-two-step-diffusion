"""Audit frozen trajectories and OT, compute reference bounds and paired contrasts."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.jcp_verify_refs import (OUT, ROOT, old, base, sha, read, write, protocol,
                                     ARMS, N, SEEDS)
from scripts.jcp_paired_scores import moments

CONTRASTS = [("B16","A16"),("B4","A4"),("A16","A16K32"),("A4","A4K32"),
             ("B16","A16K32"),("B4","A4K32"),("P9","A16"),("F16","A16"),
             ("B16","P9"),("A16","A4"),("B4","B16"),("R4","A4"),
             *(("MF",k) for k in ARMS if k!="MF")]


def export(name,rows):
    file = OUT/name
    tmp = file.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)
    return sha(file)


def gain(b,a):
    return 100*(1-a/b)


def stats(b,a):
    # axes are grid points, replicate and network seed
    delta = b-a
    by_seed = delta.mean(axis=(0,1))
    g = gain(b.mean(axis=(0,1)),a.mean(axis=(0,1)))
    return dict(before_w2=b.mean(),after_w2=a.mean(),gain_pct=gain(b.mean(),a.mean()),
                delta=delta.mean(),paired_2se=2*by_seed.std(ddof=1)/np.sqrt(len(g)),
                condition_wins=int(sum(delta.mean(axis=(1,2))>0)),
                path_wins=int(np.sum(delta.mean(axis=2)>0)),
                seed_wins=int(sum(by_seed>0)),min_gain=g.min(),max_gain=g.max(),
                **{"gain_s"+str(88+i):v for i,v in enumerate(g)})


def pack(case):
    return {k:case[k] for k in ("key","sigma","mu","region","rep","deep")}


def readcase(sign,c,minus,ph,version):
    key = c["key"]
    path = OUT/sign/(key+".npz")
    rec = read(path.with_suffix(".json"))
    assert rec["protocol"]==ph and rec["sha256"]==sha(path)
    scored = read(OUT/"scores"/sign/(key+".json"))
    assert scored["protocol"]==ph and scored["version"]==version
    assert scored["key"]==rec["key"]==key and rec["sign"]==sign
    assert scored["sources"][sign]==rec["sha256"]
    assert scored["sources"]["plus"]==sha(OUT/"plus"/path.name)
    if sign=="minus":
        assert scored["sources"]["fit"]==sha(OUT/"minus_fit.json")
    seeds = old.SEEDS if sign=="plus" else SEEDS
    levels = [16,32,64] if c["deep"] else [16,32]
    modes = {"plus":c} if sign=="plus" else {"zero":c,"refit":minus,"adapt":minus}
    raw = {}
    with np.load(path) as f, np.load(OUT/"plus"/path.name) as prev:
        np.testing.assert_array_equal(f["initial"],prev["initial"])
        for s in seeds:
            for mode in modes:
                raw[mode,s] = moments((prev if mode=="zero" or mode=="refit" else f)[f"mf{s}"].astype(float))
        refs = {k:f["ref"+str(k)].astype(float) for k in [4,8]+levels}
        if sign=="plus":
            with np.load(old.OUT/"clouds"/path.name) as oldcase:
                for name in oldcase.files:
                    np.testing.assert_array_equal(oldcase[name],f[name])
        else:
            for k,y in refs.items():
                np.testing.assert_allclose(prev[f"ref{k}"][:,1:].mean(0,dtype=float),
                                           y[:,1:].mean(0),rtol=0,atol=2e-6)
    ctr = {k:moments(y) for k,y in refs.items()}
    anchors = {k:base.anchor([c],k)[0] for k in refs}
    diag,detail,exact = [],[],[]
    for k in [8]+levels:
        j = k//2
        u,t = ctr[j]
        v,r = ctr[k]
        lower = np.sqrt(np.sum((u-v)**2)+(r-t)**2)
        upper = np.sqrt(np.mean(np.sum((refs[k]-refs[j])**2,axis=1)))
        assert 0<=lower<=upper+1e-12 and anchors[k]<=anchors[j]
        diag.append(dict(**pack(c),sign=sign,coarse=j,fine=k,x_prev=u[0],x=v[0],
                         dx=v[0]-u[0],dr=r-t,radius=r,free_dx=anchors[k]-anchors[j],
                         w2_lower=lower,w2_upper=upper))
    for mode,target in modes.items():
        g = target["targets_xyzr"]
        for l in (4,16):
            a,b = g[f"A{l}"][0],g[f"B{l}"][0]
            assert g[f"A{l}"][1:]==g[f"B{l}"][1:]
            d = a-b
            other = c["targets_xyzr"]
            assert abs(d-(other[f"A{l}"][0]-other[f"B{l}"][0]))<1e-10
            for k in levels:
                x = ctr[k][0][0]
                prev = ctr[16][0][0]
                exact_gain = (b-x)**2-(a-x)**2
                change = 2*d*(x-prev)
                assert abs(exact_gain-((b-prev)**2-(a-prev)**2)-change)<1e-12
                exact.append(dict(**pack(c),mode=mode,level=k,L=l,b=b,a=a,x=x,shift=d,
                                  gain_w2_squared=exact_gain,change_from16=change))
    required = set(product(modes,seeds,levels,ARMS,[-1,0,1,2]))
    seen = {}
    for row in scored["rows"]:
        mode,s,k,arm,d = (row[r] for r in ("mode","seed","level","arm","draw"))
        required.remove((mode,s,k,arm,d))
        assert np.isfinite(row["w2"]) and row["w2"]>=0
        if d>=0:
            assert abs(row["w2"]**2-row["center_sq"]-row["opt_scale_sq"]-row["floor"]**2)<1e-10
            shape = (mode=="adapt",s,k,d)
            assert seen.setdefault(shape,row["h"])==row["h"]
        else:
            g = modes[mode]["targets_xyzr"]
            m,t = raw[mode,s]
            x = m[0]
            if arm=="R4":
                t = g["B4"][3]
            elif arm=="F16":
                x,t = anchors[16],g["B16"][3]
            elif arm!="MF":
                v = g[arm.replace("K32","")]
                x,t = v[0],v[3]
                if arm.endswith("K32"):
                    x += anchors[32]-anchors[16]
            center,radius = ctr[k]
            assert max(abs(row["dx"]-(x-center[0])),abs(row["dr"]-(t-radius)))<1e-10
        detail.append(dict(**pack(c),metric=("particle" if d>=0 else "hist16"),**row))
    assert not required
    state = dict(sign=sign,key=key,solves=scored["solves"],gap=scored["max_gap"],
                 mass=scored["max_mass_error"],max_direct=max(scored["direct_checks"]),
                 n_checks=len(scored["direct_checks"]),replay=scored.get("old_max_diff") or 0.,
                 sim_seconds=sum(rec["seconds"].values()),score_seconds=scored["seconds"])
    return detail,diag,exact,state


def summarize(detail):
    regional,comparisons,points,transfer = [],[],[],[]
    groups = defaultdict(list)
    for row in detail:
        scopes = ["grid"] if row["level"]<=32 else []
        if row["deep"]:
            scopes.append("deep")
        for scope in scopes:
            for mode in [row["mode"]]+(["matched"] if row["mode"]=="plus" and row["seed"] in SEEDS else []):
                groups[scope,row["region"],row["level"],row["metric"],mode,row["arm"]].append(row)
    for scope,region,level,metric in sorted({key[:4] for key in groups}):
        n = (6 if scope=="grid" else (1 if region=="shear" else 2))
        common = dict(scope=scope,region=region,level=level,metric=metric,n_points=n)
        matrices = {}
        for mode in ("plus","matched","zero","refit","adapt"):
            if not groups[scope,region,level,metric,mode,"MF"]:
                continue
            ns = 5 if mode=="plus" else 3
            meta = dict(**common,mode=mode,n_seeds=ns)
            mats = {}
            for arm in ARMS:
                rows = sorted(groups[scope,region,level,metric,mode,arm],
                              key=lambda r:(r["sigma"],r["mu"],r["rep"],r["seed"],r["draw"]))
                def col(field):
                    return np.array([r[field] for r in rows])
                w = col("w2").reshape(n,2,ns,3 if metric=="particle" else 1).mean(axis=3)
                mats[arm] = w
                result = dict(**meta,arm=arm,w2=w.mean(),gain_vs_mf=gain(mats["MF"].mean(),w.mean()))
                if metric=="hist16":
                    result.update(axial_rmse=np.sqrt(np.mean(col("dx")**2)),bias=col("dx").mean(),
                                  radius_rmse=np.sqrt(np.mean(col("dr")**2)))
                else:
                    result.update(floor=col("floor").mean(),center_mse=col("center_sq").mean(),
                                  scale_mse=col("opt_scale_sq").mean())
                regional.append(result)
            cells = sorted({(r["sigma"],r["mu"]) for r in rows})
            assert len(cells)==n
            for i,(sigma,mu) in enumerate(cells):
                points.append(dict(**meta,sigma=sigma,mu=mu,**{a:w[i].mean() for a,w in mats.items()}))
            for b,a in CONTRASTS:
                comparisons.append(dict(**meta,before=b,after=a,**stats(mats[b],mats[a])))
            matrices[mode] = mats
        for b,a in [("matched","zero"),("matched","adapt"),("zero","refit"),("refit","adapt"),("zero","adapt")]:
            if a in matrices:
                for arm in ARMS:
                    transfer.append(dict(**common,arm=arm,before=b,after=a,
                                         **stats(matrices[b][arm],matrices[a][arm])))
    return regional,comparisons,points,transfer


def main():
    spec = read(OUT/"protocol.json")
    assert spec==protocol()
    ph = sha(OUT/"protocol.json")
    version = sha(ROOT/"scripts/jcp_verify_scores.py")
    for name in ["refs_done","scores_done"]:
        manifest = read(OUT/(name+".json"))
        assert manifest["protocol"]==ph
        if name=="scores_done":
            assert manifest["version"]==version and len(manifest["files"])==48
        for path,h in manifest["files"].items():
            assert sha(OUT/path)==h
    fit = read(OUT/"minus_fit.json")
    assert fit["protocol"]==ph and fit["replay_error"]<2e-5
    assert [t["key"] for t in fit["rows"]]==spec["training"]
    for s in SEEDS:
        path = OUT/"models"/str(s)
        info = read(path/"ready.json")
        assert info["protocol"]==ph and info["sha256"]==sha(path/"mf_two_param.pt")
        log = read(path/"training_log.json")
        assert log["cells"]==spec["training"] and log["steps"]==1440000 and log["seed"]==s
        assert log["batch_size"]==4096 and log["conditioning"]=="log10"
        assert all(np.isfinite(row["loss"]) for row in log["rows"])
    for t in fit["rows"]:
        file = OUT/"train_minus"/"clouds"/(t["key"]+".npz")
        info = read(file.with_suffix(".json"))
        assert info["row"]==t and info["sha256"]==sha(file) and info["protocol"]==ph
        with np.load(file) as f:
            for k,name in ((4,"reference"),(16,"fine")):
                c,r = moments(f[name])
                np.testing.assert_allclose([*c,r],[*(t[f"c{k}_{j}"] for j in "xyz"),t[f"r{k}"]],atol=1e-12,rtol=0)
    detail,refs,exact,states = [],[],[],[]
    for sign in ("plus","minus"):
        for c,minus in zip(spec["cases"],fit["cases"],strict=True):
            assert pack(c)==pack(minus)
            rows,diag,ex,state = readcase(sign,c,minus,ph,version)
            detail.extend(rows)
            refs.extend(diag)
            exact.extend(ex)
            states.append(state)
    assert len(detail)==30240 and len(refs)==156 and len(exact)==432
    regional,pairs,point,transfer = summarize(detail)
    files = {name+".csv":export(name+".csv",data) for name,data in (
        ("detail",detail),("references",refs),("exact",exact),("paths",states),
        ("regional",regional),("paired",pairs),("conditions",point),("transfer",transfer))}
    audit = dict(protocol=ph,files=files,report_script=sha(Path(__file__)),
                 scores_version=version,n_rows=len(detail),paths=len(states),
                 max_direct=max(r["max_direct"] for r in states),
                 max_gap=max(r["gap"] for r in states),max_mass=max(r["mass"] for r in states),
                 max_replay=max(r["replay"] for r in states),minus_B4_replay=fit["replay_error"],
                 **{k:sum(r[k] for r in states) for k in ("solves","sim_seconds","score_seconds","n_checks")})
    write(OUT/"audit.json",audit)
    print(audit)
    for r in pairs:
        if r["scope"]=="grid" and r["metric"]=="particle" and r["region"]=="joint" and (
                r["before"],r["after"]) in CONTRASTS[:2]:
            print(*(r[k] for k in ("mode","level","before","after","gain_pct","condition_wins","seed_wins")))


if __name__=="__main__":
    main()
