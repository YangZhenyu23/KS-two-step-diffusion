"""Independent reverse reduced-cost check of stored full-cloud transport certificates."""
from pathlib import Path
import sys,time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from .physics import OUT,sha,read,write,export,log
from .panel import PLAN,PANEL,inputs,levels,hash_array,tag
from .score import SCORES
from .mesh_panel import DIR as MESH
from .panel_report import REPORT
from .bridge import ARCH,DEST as HIST,SIGNS,SHARED,cloudpath,arc
from .full_transport import DIR,LOCK,design,MAIN,FINE
from .paired_statistics import by,mean,contrast,common


def reverse(x,y,perm,v,rng):
    # Original pricing code searched columns given v. Here keep the tight
    # rows u and recover the best feasible columns in the reverse orientation.
    n = len(x)
    assert x.shape==y.shape==(n,3) and perm.shape==v.shape==(n,)
    assert np.array_equal(np.bincount(perm,minlength=n),np.ones(n,dtype=np.int64))
    costs = ((x-y[perm])**2).sum(1)
    u = costs-v[perm]
    M = u.max()
    tree = cKDTree(np.c_[x,np.sqrt(M-u)])
    _,i = tree.query(np.c_[y,np.zeros(n)],k=1,p=2,eps=0.,workers=1)
    alt = ((x[i]-y)**2).sum(1)-u[i]
    upper = costs.mean()
    lower = alt.mean()+u.mean()
    path = np.linalg.norm(x-y)/np.sqrt(n)
    sub = rng.choice(n,6,replace=False)
    dense = (cdist(x,y[sub],"sqeuclidean")-u[:,None]).min(0)
    check = float(np.max(abs(alt[sub]-dense)))
    gap = float(abs(upper-lower))
    violation = float(np.max(abs(alt-v)))
    assert gap<=2.e-15 and violation<=3.e-13 and check<=2.e-13
    assert np.sqrt(upper)<=path+1.e-12
    return dict(recomputed=np.sqrt(upper),reverse_gap=gap,reverse_defect=violation,
                reverse_dense_check=check,permutation_path=path,
                reverse_lower=np.sqrt(max(0.,lower)),moved_check=int((perm!=np.arange(n)).sum()))


def audit_one(meta,ph,rng):
    info = read(meta)
    file = meta.with_suffix(".npz")
    assert info["design"]==ph and sha(file)==info["sha256"]
    first = info["rows"][0]
    name,g,level = first["key"],first["g"],first["level"]
    panel = first["panel"]=="main"
    if panel:
        src = PANEL/"clouds"/(name+".npz")
        assert info["source"]==sha(src)
        with np.load(src) as f:
            x = f[meta.stem]
        prior = read(SCORES/(name+".json"))["rows"]+read(MESH/(name+".json"))["rows"]
        index = {r["method"]:r for r in prior if r["g"]==g and r["level"]==r["pred_steps"]==level}
        methods = list(MAIN if level==32 else FINE)
        sub = None
        assert len(x)==65536
    else:
        c = next(c for c in read(ARCH/"protocol.json")["cases"] if c["key"]==name)
        sign = "plus" if g==1 else "minus"
        path,hs = arc(c,sign)
        with np.load(path) as f:
            x = f["ref32"].astype(float)
        cloud = cloudpath(c,sign,0)
        assert info["source"]==[hs,sha(cloud)]
        sub = np.load(cloud)
        methods = SHARED
        assert len(x)==100000
    assert info["reference"]==hash_array(x)
    assert methods==[r["method"] for r in info["rows"]]
    rows = []
    with np.load(file) as f:
        for rec in info["rows"]:
            k = rec["method"]
            assert rec["key"]==name and rec["level"]==level and rec["g"]==g
            assert rec["n"]==len(x)
            y = f[k+"_y"] if panel else sub[k]
            assert hash_array(y)==rec["predicted"]
            test = reverse(x,y,f[k+"_perm"],f[k+"_v"],rng)
            assert abs(test["recomputed"]-rec["w2"])<1.e-12
            assert abs(test["permutation_path"]-rec["path"])<1.e-12
            assert rec["gap"]<=1.e-15 and rec["max_defect"]<=2.e-13
            assert test["moved_check"]==rec["moved"]
            if panel and k in index:
                prev = index[k]
                assert abs(prev["path"]-rec["path"])<1.e-10
                assert max(prev["lower"],prev["axial"],np.sqrt(3)*prev["paired"])<=rec["w2"]+1.e-10
            rows.append(dict(**rec,**test,moved_fraction=rec["moved"]/rec["n"],
                        relative_change=1.-rec["w2"]/rec["path"] if rec["path"] else 0.,
                        identity_optimal=int(rec["moved"]==0)))
    if sub is not None:
        sub.close()
    return rows


def summarize(data):
    tab,rates,cells = [],[],[]
    for row in data:
        row.setdefault("region","main")
    keys = "panel region level g"
    for k,items in by(data,keys).items():
        key = common(keys,k)
        methods = by(items,"method")
        for (m,),sub in methods.items():
            u = {a:mean([r[a] for r in sub]) for a in
                 ("path","w2","moved_fraction","relative_change","identity_optimal")}
            tab.append(dict(**key,method=m,paths=len(sub),**u,
                        max_relative_change=max(r["relative_change"] for r in sub),
                        max_moved_fraction=max(r["moved_fraction"] for r in sub)))
            for (s,t),c in by(sub,"sigma mu").items():
                cells.append(dict(**key,method=m,sigma=s,mu=t,paths=len(c),
                                w2=mean([r["w2"] for r in c]),path=mean([r["path"] for r in c]),
                                moved_fraction=mean([r["moved_fraction"] for r in c])))
            if m=="p8d8":
                continue
            z = contrast(methods[("p8d8",)],sub,"w2","sigma mu",ci=key["level"]==32)
            rates.append(dict(**key,candidate="p8d8",control=m,**z))
    return dict(matching_means=tab,matching_contrasts=rates,matching_cells=cells)


def run(limit=None):
    assert design()==read(LOCK)
    ph = sha(LOCK)
    if limit is None:
        done = read(DIR/"done.json")
        assert done["design"]==ph and len(done["files"])==288
        paths = [DIR/v for v in sorted(done["files"])]
        assert all(sha(p)==done["files"][p.relative_to(DIR).as_posix()] for p in paths)
    else:
        paths = [q for sub in ("archive","panel") for q in sorted((DIR/sub).glob("*.json"))[:limit]]
    rng = np.random.default_rng(6144881)
    data = []
    for i,path in enumerate(paths):
        data.extend(audit_one(path,ph,rng))
        if i%25==24:
            log("REVERSE",i+1,len(data))
    if limit is not None:
        log("MATCH PARTIAL STRUCTURAL CHECK",len(data),max(x["reverse_gap"] for x in data))
        return
    assert len(data)==2160
    unique = set((r["panel"],r["key"],r["level"],r["g"],r["method"]) for r in data)
    assert len(unique)==len(data)
    assert len([r for r in data if r["panel"]=="archive"])==240
    assert len([r for r in data if r["panel"]=="main" and r["level"]==32])==1728
    REPORT.mkdir(exist_ok=True)
    all_tables = dict(matching_raw=data,**summarize(data))
    tables = {k+".csv":export(REPORT/(k+".csv"),v) for k,v in all_tables.items()}
    checks = read(OUT/"assignment_checks.json")
    assert len(checks["rows"])==50 and checks["code"]==read(LOCK)["code"]["assignment"]
    info = dict(protocol=ph,source=sha(DIR/"done.json"),script=sha(Path(__file__)),
            files=tables,rows=len(data),points_checked=sum(r["n"] for r in data),
            reference_unit="One whole equal-weight empirical measure per cloud. Signs paired. "
                "Position error and empirical W2 are distinct. Common path only, not a weak or "
                "independent-cloud error guarantee. Intervals resample paths within fixed cells.",
            reverse="Reconstruct tight source potentials from stored column prices and assignment. "
                "Reprice all columns in the reverse direction plus dense calculation of six "
                "random columns per solve. Check original and reverse gaps on squared cost. "
                "No random support subsampling used to produce these transport scores.",
            max_dense_benchmark=max(r["error"] for r in checks["rows"]),
            max_gaps={k:max(r[k] for r in data) for k in
                    ("gap","max_defect","reverse_gap","reverse_defect","reverse_dense_check")})
    write(REPORT/"matching_audit.json",info)
    log("FULL MATCH REPORT DONE",len(data),info["max_gaps"])


if __name__=="__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else None)
