"""Exploratory non-neural comparator. Independent Brownian draws, no test tuning.

Run in a single CPU process after or during jcp_verify_refs.py.
"""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
             "POT_BACKEND_DISABLE_PYTORCH","POT_BACKEND_DISABLE_JAX",
             "POT_BACKEND_DISABLE_CUPY","POT_BACKEND_DISABLE_TENSORFLOW"):
    os.environ[name] = "1"
from pathlib import Path
import time
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_verify_refs import OUT, SEEDS, read, write, sha, log, N
from scripts.jcp_verify_scores import variants, M
from scripts.jcp_paired_scores import moments
from fullscale import evaluate as ev

DEST = OUT/"free_control"
STEPS = (4,32)
ARMS = ("MF","B4","A4","A4K32","B16","A16","A16K32")


def free(x,c,seed):
    y = x.astype(float,copy=True)
    z = y.copy()
    rng = np.random.default_rng(seed)
    block = np.zeros_like(y)
    dt = .02/32
    factor = np.sqrt(2*c["mu"]*dt)
    for j in range(32):
        noise = rng.standard_normal(y.shape)
        y[:,0] += c["sigma"]*dt*np.exp(-y[:,1]**2-y[:,2]**2)
        y += factor*noise
        block += noise
        if (j+1)%8==0:
            z[:,0] += c["sigma"]*dt*8*np.exp(-z[:,1]**2-z[:,2]**2)
            z += factor*block
            block.fill(0)
    np.testing.assert_allclose(z[:,1:],y[:,1:],atol=2e-13,rtol=0)
    return {4:z.astype(np.float32).astype(float),32:y.astype(np.float32).astype(float)}


def run_case(i,sign,case,ph):
    file = OUT/sign/(case["key"]+".npz")
    info = read(file.with_suffix(".json"))
    assert info["sha256"]==sha(file) and info["protocol"]==sha(OUT/"protocol.json")
    dest = DEST/sign/file.with_suffix(".json").name
    sources = dict(cloud=info["sha256"])
    if sign=="minus":
        sources["fit"] = sha(OUT/"minus_fit.json")
    if dest.is_file():
        record = read(dest)
        assert record["protocol"]==ph and record["sources"]==sources
        return
    start = time.perf_counter()
    with np.load(file) as f:
        x = f["initial"]
        ref = f["ref32"].astype(float)
    assert x.shape==ref.shape==(N,3)
    weights = np.full(M,1/M)
    gaps,mass,checks,rows = [],[],[],[]
    def solve(a,b):
        result = ev.solve((a,weights),(b,weights))
        assert result["primal_dual_gap_available"]
        gaps.append(result["primal_dual_gap"])
        mass.append(result["marginal_residual"])
        return result["w2_squared"]
    for s in SEEDS:
        rng = np.random.default_rng(case["draw_seed"]+s)
        draws = [(rng.choice(N,M,replace=False),rng.choice(N,M,replace=False)) for _ in range(3)]
        for k,raw in free(x,case,19000000+100*i+s).items():
            pred = variants(raw,case)
            for d,(a,b) in enumerate(draws):
                y = ref[a]
                m,r = moments(y)
                c,t = moments(raw[b])
                h = solve((y-m)/r,(raw[b]-c)/t)
                assert 0<=h<=2
                for key in ARMS:
                    sub = pred[key][b]
                    loc,scale = moments(sub)
                    w2 = np.sqrt(np.sum((loc-m)**2)+(scale-r)**2+scale*r*h)
                    if s==88 and d==0 and key=="MF":
                        checks.append(abs(w2-np.sqrt(solve(y,sub))))
                        assert checks[-1]<2e-5
                    rows.append(dict(seed=s,steps=k,arm=("raw" if key=="MF" else key),
                                     draw=d,w2=w2,h=h,floor=r*np.sqrt(h-h*h/4)))
    assert len(rows)==126 and len(checks)==2 and len(gaps)==20
    write(dest,dict(protocol=ph,sources=sources,seconds=time.perf_counter()-start,
                    solves=len(gaps),gap=max(gaps),mass=max(mass),checks=checks,rows=rows))
    log("FREE",sign,case["key"],round(time.perf_counter()-start,1),max(checks))


def main():
    import ot
    DEST.mkdir(parents=True,exist_ok=True)
    spec = read(OUT/"protocol.json")
    plan = dict(parent=sha(OUT/"protocol.json"),version=sha(Path(__file__)),
                scorer=sha(Path(__file__).with_name("jcp_verify_scores.py")),
                exploratory=True,steps=list(STEPS),arms=list(ARMS),seeds=SEEDS,reference=32,
                design="Use the same initial as MF. Independent chi=0 trajectories, "
                "seed 19000000+100*case_index+seed, increments summed from 32 to 4, "
                "no force. Same raw predictions across signs. Score three matched "
                "draws of 5000 at each cell and seed. MF here denotes raw free cloud. "
                "Other arms only use the sign-specific target moments computed for MF. "
                "Compare with matched plus or adapted minus on the SAME 3 seeds.",
                pot=ot.__version__,numpy=np.__version__)
    path = DEST/"protocol.json"
    if path.exists():
        assert read(path)==plan
    else:
        write(path,plan)
    ph = sha(path)
    log("FREE CONTROL",ph)
    files = {}
    for sign in ("plus","minus"):
        (DEST/sign).mkdir(exist_ok=True)
        for i,c in enumerate(spec["cases"]):
            while not (OUT/sign/(c["key"]+".json")).is_file():
                time.sleep(5)
            target = c if sign=="plus" else read(OUT/"minus_fit.json")["cases"][i]
            assert target["key"]==c["key"]
            run_case(i,sign,target,ph)
            file = DEST/sign/(c["key"]+".json")
            files[file.relative_to(DEST).as_posix()] = sha(file)
    write(DEST/"done.json",dict(protocol=ph,files=files))
    log("FREE DONE")


if __name__=="__main__":
    main()
