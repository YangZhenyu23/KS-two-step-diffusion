"""CPU scoring of the frozen verification protocol. Start alongside jcp_verify_refs.py."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fullscale import evaluate as ev
from scripts.jcp_paired_scores import moments, M
from scripts.jcp_verify_refs import OUT, ROOT, ARMS, SEEDS, N, old, base, log, read, write, sha


def variants(raw, target):
    c, r = moments(raw)
    v = (raw-c)/r
    g = target["targets_xyzr"]
    result = {"MF": raw, "R4": c + g["B4"][3]*v}
    for key, row in g.items():
        result[key] = np.asarray(row[:3]) + row[3]*v
    x16 = base.anchor([target], 16)[0]
    shift = base.anchor([target], 32)[0] - x16
    for k in ("A4", "A16"):
        result[k+"K32"] = result[k] + np.array([shift, 0., 0.])
    result["F16"] = result["B16"] + np.array([x16-g["B16"][0], 0., 0.])
    assert set(ARMS)==set(result)
    return result


def score(seed, case, levels, ref_path, raw_path, targets, edges):
    import ot
    with np.load(ref_path) as f:
        ref = {i:f[f"ref{i}"].astype(float) for i in levels}
    with np.load(raw_path) as f:
        raw = f[f"mf{seed}"].astype(float)
    predictions = {(mode,k):x for mode, target in targets.items()
                   for k,x in variants(raw,target).items()}
    hist = {k:ev.measure(v,edges,16) for k,v in predictions.items()}
    full = {k:moments(v) for k,v in predictions.items()}
    gaps, masses, checks, rows = [], [], [], []
    def solve(a,b):
        out = ev.solve(a,b)
        assert out["primal_dual_gap_available"]
        gaps.append(out["primal_dual_gap"])
        masses.append(out["marginal_residual"])
        return out
    rng = np.random.default_rng(case["draw_seed"]+seed)
    draws = [(rng.choice(N,M,replace=False),rng.choice(N,M,replace=False)) for _ in range(3)]
    weights = np.full(M, 1./M)
    for level,y in ref.items():
        center,radius = moments(y)
        h_ref = ev.measure(y,edges,16)
        for (mode,key),(c,r) in full.items():
            rows.append(dict(mode=mode,arm=key,seed=seed,level=level,draw=-1,
                             w2=solve(h_ref,hist[mode,key])["w2"],
                             dx=c[0]-center[0],dr=r-radius,center_sq=float(np.sum((c-center)**2))))
        for d,(a,b) in enumerate(draws):
            sub = y[a]
            c,r = moments(sub)
            m,t = moments(raw[b])
            h = solve(((sub-c)/r,weights),((raw[b]-m)/t,weights))["w2_squared"]
            assert 0 <= h <= 2
            floor2 = r*r*(h-h*h/4)
            for (mode,key),x in predictions.items():
                sample = x[b]
                loc,scale = moments(sample)
                center_sq = float(np.sum((loc-c)**2))
                opt_scale_sq = (scale-r*(1-h/2))**2
                w2_sq = center_sq+(r-scale)**2+scale*r*h
                assert abs(w2_sq-center_sq-opt_scale_sq-floor2)<1e-11
                if seed==SEEDS[0] and d==0 and key=="A16":
                    direct = solve((sub,weights),(sample,weights))["w2"]
                    checks.append(abs(direct-np.sqrt(w2_sq)))
                    assert checks[-1]<2e-5
                rows.append(dict(mode=mode,arm=key,seed=seed,level=level,draw=d,
                                 w2=np.sqrt(w2_sq),h=h,floor=np.sqrt(floor2),
                                 center_sq=center_sq,opt_scale_sq=opt_scale_sq))
    return dict(rows=rows,checks=checks,solves=len(gaps),gap=max(gaps),mass=max(masses),
                pot=ot.__version__)


def process(sign, case, minus, ph, version, pool):
    key = case["key"]
    dest = OUT/"scores"/sign/(key+".json")
    ref = OUT/sign/(key+".npz")
    plus = OUT/"plus"/ref.name
    sources = {}
    for path in {plus,ref}:
        marker = read(path.with_suffix(".json"))
        assert marker["protocol"]==ph and marker["sha256"]==sha(path)
        sources[path.parent.name] = marker["sha256"]
    if sign=="minus":
        sources["fit"] = sha(OUT/"minus_fit.json")
    if dest.exists():
        prior = read(dest)
        assert prior["protocol"]==ph and prior["version"]==version and prior["sources"]==sources
        return
    start = time.perf_counter()
    levels = [16,32,64] if case["deep"] else [16,32]
    if sign=="plus":
        jobs = [(plus,{"plus":case},old.SEEDS)]
    else:
        assert minus["key"]==key and minus["draw_seed"]==case["draw_seed"]
        with np.load(plus) as a,np.load(ref) as b:
            np.testing.assert_array_equal(a["initial"],b["initial"])
        jobs = [(plus,{"zero":case,"refit":minus},SEEDS),(ref,{"adapt":minus},SEEDS)]
    bounds = []
    def add(x):
        bounds.append(np.array([x.min(0),x.max(0)]))
    with np.load(ref) as f:
        for k in levels:
            add(f[f"ref{k}"].astype(float))
    for path,targets,seeds in jobs:
        with np.load(path) as f:
            for seed in seeds:
                raw = f[f"mf{seed}"].astype(float)
                for target in targets.values():
                    for x in variants(raw,target).values():
                        add(x)
    edges = ev.shared_edges(bounds,16)
    futures = [pool.submit(score,s,case,levels,ref,path,targets,edges)
               for path,targets,seeds in jobs for s in seeds]
    records = [f.result() for f in futures]
    rows = [row for rec in records for row in rec["rows"]]
    checks = [x for rec in records for x in rec["checks"]]
    assert len(checks)==len(levels)*(1 if sign=="plus" else 3)
    assert len(rows)==4*len(ARMS)*len(levels)*(5 if sign=="plus" else 9)
    # Independently re-solve 16-step particle scores including normalized OT.
    if sign=="plus":
        prev = read(old.OUT/"scores"/dest.name)
        data = {(r["seed"],r["arm"],r["draw"]):r["w2"] for r in prev["rows"]
                if r["level"]==16 and r["draw"]>=0}
        common = [abs(r["w2"]-data[r["seed"],r["arm"],r["draw"]]) for r in rows
                  if r["level"]==16 and r["draw"]>=0 and r["arm"] in old.ARMS]
        assert len(common)==105 and max(common)<1e-8
    write(dest,dict(key=key,protocol=ph,version=version,sources=sources,
                    seconds=time.perf_counter()-start,edges=np.array(edges).tolist(),
                    pot=records[0]["pot"],solves=sum(r["solves"] for r in records),
                    max_gap=max(r["gap"] for r in records),
                    max_mass_error=max(r["mass"] for r in records),
                    direct_checks=checks,old_max_diff=max(common) if sign=="plus" else None,
                    rows=rows))
    log("SCORED",sign,key,round(time.perf_counter()-start,2),"s",max(checks))


def main():
    spec = read(OUT/"protocol.json")
    ph = sha(OUT/"protocol.json")
    version = sha(Path(__file__))
    assert spec["arms"]==ARMS and spec["benchmark_seeds"]==list(old.SEEDS)
    assert spec["attraction_seeds"]==SEEDS and M==5000
    log("SCORE QUEUE",ph,version)
    files = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for sign in ("plus","minus"):
            folder = OUT/"scores"/sign
            folder.mkdir(parents=True,exist_ok=True)
            other = None
            for i,case in enumerate(spec["cases"]):
                marker = OUT/sign/(case["key"]+".json")
                while not marker.is_file():
                    time.sleep(5)
                if sign=="minus":
                    fit = read(OUT/"minus_fit.json")
                    assert fit["protocol"]==ph
                    other = fit["cases"][i]
                process(sign,case,other,ph,version,pool)
                p = folder/marker.name
                files[p.relative_to(OUT).as_posix()] = sha(p)
    write(OUT/"scores_done.json",dict(protocol=ph,version=version,files=files))
    log("SCORES DONE")


if __name__=="__main__":
    if os.name=="nt":
        import msvcrt
        lock = (OUT/"scorer.tmp").open("a+b")
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    main()
