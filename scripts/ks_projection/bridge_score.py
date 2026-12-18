"""Exact finite transport on the original draws. Verify primal feasibility and all dual constraints."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
             "POT_BACKEND_DISABLE_PYTORCH","POT_BACKEND_DISABLE_JAX",
             "POT_BACKEND_DISABLE_CUPY","POT_BACKEND_DISABLE_TENSORFLOW"):
    os.environ[name]="1"
from pathlib import Path
import time,sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from .physics import sha,read,write,log,ROOT
from .bridge import DEST,ARCH,PLAN,N,SIGNS,SEEDS,SHARED,INDEPENDENT,design,arc,cloudpath
from .panel import guarded
from scripts.jcp_verify_scores import variants,M
from scripts.jcp_paired_scores import moments
DIR = DEST/"scores"
SPEC = DIR/"design.json"
ARMS = ["MF","B4","A4","B16","A16","A4K32","A16K32"]


def manifest():
    import ot,scipy
    return dict(parent=sha(PLAN),script=sha(Path(__file__)),numpy=np.__version__,
                pot=ot.__version__,scipy=scipy.__version__,draws=3,M=M,arms=ARMS,
                primary="Exact empirical W2 for 5000 particles drawn from each 100000 cloud. "
                  "Independent noise, shared initial. All independent generators vs the same ref32. "
                  "No angle, histogram, extrapolation or entropic regularization. Compare with "
                  "archived 3-seed matched MF, B4, A4, B16 and A16. Analyze each sign and region "
                  "separately with the parameter pair as unit. No inferential use of draw count.",
                scale="Self uses reference indices a and b drawn separately without replacement "
                  "within each sample. Other uses b from the other initial and Brownian realization "
                  "of the same parameter cell. Neither is a lower bound or a bias correction.",
                sensitivity="Replace ref32 by five approximations computed on identical initial, "
                  "Brownian increments and reference indices. Use the frozen calibrated network "
                  "clouds for plus/zero/refit/adapt, compute shape OT once per distinct raw shape "
                  "per proxy. Direct check A16 for s88,d0. Check each shift against a same-index "
                  "upper bound on empirical W2. No assumption that a proxy preserves rankings.",
                solver="POT network simplex. All nonnegative plans, actual row and column sums, "
                  "objective vs reported, primal-dual gap and all dual inequalities checked. "
                  "Record absolute errors on the solved costs, including normalized costs. "
                  "Finite arithmetic tolerances. Self, other, archived free32 and normalized "
                  "scores re-use the exact same frozen draw indices.")


def solve(y,z,stats):
    import ot
    from scipy.spatial.distance import cdist
    assert y.shape==z.shape==(M,3)
    weights = np.full(M,1./M)
    cost = cdist(y,z,"sqeuclidean")
    G,info = ot.emd(weights,weights,cost,numItermax=5000000,log=True,numThreads=1)
    assert int(info["result_code"])==1
    mass = max(abs(G.sum(axis=0)-weights).max(),abs(G.sum(axis=1)-weights).max())
    low = G.min()
    primal = np.einsum("ij,ij->",G,cost)
    u,v = info["u"],info["v"]
    dual = u@weights+v@weights
    gap = abs(primal-dual)
    objective = abs(primal-info["cost"])
    cost -= u[:,None]
    cost -= v[None,:]
    slack = max(0.,-cost.min())
    assert mass<1e-10 and low>=-1e-14 and gap<1e-8 and slack<5e-8 and objective<1e-9, (
        mass,low,gap,slack,objective)
    stats.append(dict(mass=float(mass),gap=float(gap),slack=float(slack),
                      objective=float(objective),negative=float(max(0.,-low))))
    return np.sqrt(max(0.,primal))


def inputs(c,other,sign,seed):
    a,b = cloudpath(c,sign,seed),cloudpath(c,sign,0)
    for p in (a,b):
        while not p.with_suffix(".json").is_file():
            time.sleep(2)
        t = read(p.with_suffix(".json"))
        assert t["design"]==sha(PLAN) and t["sha256"]==sha(p)
        assert t["source"]==read((ARCH/sign/(c["key"]+".json")))["sha256"]
    return dict(independent=a,shared=b,ref=arc(c,sign)[0],plus=arc(c,"plus")[0],
          other=arc(other,sign)[0],archived=ARCH/"scores"/sign/(c["key"]+".json"),
          free=ARCH/"free_control"/sign/(c["key"]+".json"))


def task(c,minus,other,sign,s,d,ph):
    out = DIR/sign/(c["key"]+f"_s{s}_d{d}.json")
    files = inputs(c,other,sign,s)
    src = {k:sha(p) for k,p in files.items()}
    if out.exists():
        prior = read(out)
        assert prior["protocol"]==ph and prior["sources"]==src
        return str(out)
    t0 = time.perf_counter()
    assert minus["key"]==c["key"] and minus["draw_seed"]==c["draw_seed"]
    assert (other["sigma"],other["mu"])==(c["sigma"],c["mu"]) and (other["rep"]^1)==c["rep"]
    rng = np.random.default_rng(c["draw_seed"]+s)
    for _ in range(d+1):
        a,b = rng.choice(N,M,replace=False),rng.choice(N,M,replace=False)
    old = {(v["mode"],v["arm"]):v["w2"] for v in read(files["archived"])["rows"]
           if (v["seed"],v["draw"],v["level"])==(s,d,32)}
    oldfree = next(v["w2"] for v in read(files["free"])["rows"] if
                   (v["seed"],v["draw"],v["steps"],v["arm"])==(s,d,32,"raw"))
    checks,stats,rows,proxy = [],[],[],[]
    with np.load(files["ref"]) as f,np.load(files["other"]) as h:
        ref = f["ref32"].astype(float)
        y = ref[a]
        baseline = {"self":ref[b],"other":h["ref32"][b].astype(float)}
    with np.load(files["independent"]) as f:
        assert f.files==INDEPENDENT
        for name in INDEPENDENT+list(baseline):
            z = f[name][b] if name in INDEPENDENT else baseline[name]
            dis = solve(y,z,stats)
            rows.append(dict(method=name,w2=dis))
            if name=="free":
                checks.append(abs(dis-oldfree))
        assert max(checks)<2e-8
    truth = {}
    with np.load(files["shared"]) as f:
        assert f.files==SHARED
        for name in SHARED:
            alt = f[name]
            err = np.linalg.norm(alt-ref)/np.sqrt(N)
            bound = np.linalg.norm(alt[a]-y)/np.sqrt(M)
            truth[name] = (alt[a],err,bound)
    jobs = [("plus",dict(plus=c))] if sign=="plus" else [
            ("plus",dict(zero=c,refit=minus)),("ref",dict(adapt=minus))]
    for source,targets in jobs:
        with np.load(files[source]) as f:
            raw = f[f"mf{s}"].astype(float)
        preds = {}
        for mode,target in targets.items():
            for k,v in variants(raw,target).items():
                if k in ARMS:
                    preds[mode,k]=v[b]
        loc,scale = moments(raw[b])
        rawn = (raw[b]-loc)/scale
        for method,(ys,err,bound) in truth.items():
            center,radius = moments(ys)
            h = solve((ys-center)/radius,rawn,stats)**2
            assert 0<=h<=2
            for (mode,k),z in preds.items():
                m,r = moments(z)
                v = np.sqrt(np.sum((m-center)**2)+(r-radius)**2+r*radius*h)
                if s==88 and d==0 and k=="A16":
                    direct = solve(ys,z,stats)
                    checks.append(abs(v-direct))
                assert abs(v-old[mode,k])<=bound+1e-8
                proxy.append(dict(mode=mode,method=method,arm=k,full_path=err,upper=bound,
                                  archived=old[mode,k],replacement=v,delta=v-old[mode,k]))
    assert max(checks)<2e-8
    sec = time.perf_counter()-t0
    maxima = {k:max(item[k] for item in stats) for k in stats[0]}
    write(out,dict(protocol=ph,sources=src,sign=sign,key=c["key"],seed=s,draw=d,M=M,
                   solves=len(stats),maxima=maxima,checks=checks,rows=rows,proxy=proxy,seconds=sec))
    log("OT",sign,c["key"],s,d,len(stats),round(sec,2))
    return str(out)


def run(nworkers=3):
    assert M==5000 and N==100000
    assert design()==read(PLAN)
    DIR.mkdir(exist_ok=True)
    for sign in SIGNS:
        (DIR/sign).mkdir(exist_ok=True)
    info = manifest()
    if SPEC.exists():
        assert read(SPEC)==info
    else:
        write(SPEC,info)
    ph = sha(SPEC)
    log("OT DESIGN",ph,nworkers)
    cases = read(ARCH/"protocol.json")["cases"]
    minus = read(ARCH/"minus_fit.json")["cases"]
    files = {}
    with ProcessPoolExecutor(max_workers=nworkers) as pool:
        all_jobs = [pool.submit(task,c,minus[i],cases[i^1],sign,s,d,ph)
                    for i,c in enumerate(cases) for sign in SIGNS for s in SEEDS for d in range(3)]
        try:
            for job in as_completed(all_jobs):
                p = Path(job.result())
                files[p.relative_to(DIR).as_posix()] = sha(p)
        except BaseException:
            for job in all_jobs:
                job.cancel()
            raise
    assert len(files)==432
    write(DEST/"scores_done.json",dict(design=ph,files=files))
    log("BRIDGE OT DONE")


if __name__=="__main__":
    guarded(lambda:run(int(sys.argv[1]) if len(sys.argv)>1 else 3),"ot_lock",DEST)
