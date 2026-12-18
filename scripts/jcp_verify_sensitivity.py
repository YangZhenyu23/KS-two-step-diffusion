"""Exploratory conditioning/label-budget diagnostics. Never changes the locked fit."""
from pathlib import Path
import time
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_response import WORK, OUT, ROOT, base, read, write, sha, training_row, response, brownian
from scripts.jcp_response_blind import PROTOCOL


def gram_blocks(n):
    blocks = []
    for row in base.load("round6_v1/training_moments.csv"):
        x,target,s,m,inc = training_row(row,n)
        p,d = response(x,s,m,inc)
        f = d.reshape(-1,d.shape[-1])
        blocks.append((f.T@f,f.T@(target-p).ravel()))
    return blocks


def solve(blocks,ix,ridge=1e-5):
    g = sum(blocks[i][0] for i in ix)
    r = sum(blocks[i][1] for i in ix)
    col = np.sqrt(np.diag(g))
    C = g/col[:,None]/col[None,:]
    v = np.linalg.solve(C+ridge*np.eye(len(C)),r/col)/col
    return dict(coef=v.tolist(),ridge=ridge,cells=list(map(int,ix)),
                cond_standardized=float(np.linalg.cond(C+ridge*np.eye(len(C)))))


def main():
    state = WORK/"sensitivity"
    state.mkdir(exist_ok=True)
    blocks = gram_blocks(4096)
    models = {key:solve(blocks,range(45),ridge) for key,ridge in
              [("weak",1e-7),("standard",1e-5),("strong",1e-3)]}
    model = read(PROTOCOL)["models"]["tangent"]["coef"]
    np.testing.assert_allclose(model,models["standard"]["coef"],rtol=1e-7,atol=1e-8)
    models["small_sample"] = solve(gram_blocks(512),range(45))
    perm = np.random.default_rng(34623).permutation(45)
    for i in range(3):
        models[f"drop{i}"] = solve(blocks,np.sort(np.delete(perm,np.arange(i*15,i*15+15))))
    version = sha(Path(__file__))
    write(state/"spec.json",dict(version=version,parent=sha(PROTOCOL),models=models,
          design="Explore regularization on the reused 12 points with 100k particles. "
                 "small_sample uses 512 paths for each fit block instead of 4096. drop0-2 "
                 "remove disjoint sets of 15 of 45 training cells. No selection from these runs."))
    # Precompute the linear displacement for each model on the same free paths.
    # Evaluate the seven columns at once via matrix products for each step.
    from scripts.jcp_response import basis,T
    beta = np.array([r["coef"] for r in models.values()]).T.copy()
    cases = read(OUT/"protocol.json")["cases"]
    for i,c in enumerate(cases):
        key = c["key"]
        tick = time.perf_counter()
        with np.load(OUT/"plus"/(key+".npz")) as f:
            p = f["initial"].astype(float)
            ref = f["ref32"].astype(float)
        s,m,dt = c["sigma"],c["mu"],T/32
        d = np.zeros((len(p),3,len(models)))
        noises = brownian(c)
        for j,z in enumerate(noises):
            a = s*dt*np.exp(-p[:,1]**2-p[:,2]**2)
            d[:,0] -= (2*a[:,None])*(p[:,1,None]*d[:,1]+p[:,2,None]*d[:,2])
            p[:,0] += a
            fx,fy,y,v = basis(p,j*dt,(j+1)*s*dt,m)
            radial = fy@beta[fx.shape[1]:]
            for dim,drift in enumerate((fx@beta[:fx.shape[1]],y[:,None]*radial,v[:,None]*radial)):
                d[:,dim] += dt*(drift-drift.mean(0))
            p += np.sqrt(2*m*dt)*z
        metrics = []
        for j,name in enumerate(models):
            e = p+d[:,:,j]-ref
            metrics.append(dict(key=key,name=name,path=np.sqrt(np.mean(np.sum(e*e,axis=1))),
                                dx=e[:,0].mean()))
        primary = read(WORK/"reuse"/("plus_"+key+".json"))["rows"][-1]
        assert primary["name"]=="tangent" and abs(metrics[1]["path"]-primary["path"])<1e-10
        write(state/(key+".json"),dict(version=version,metrics=metrics))
        print(i,key,round(time.perf_counter()-tick,2),flush=True)
    files = [state/(c["key"]+".json") for c in cases]
    write(state/"done.json",dict(version=version,spec=sha(state/"spec.json"),
                                files={f.name:sha(f) for f in files}))
    print("DONE")


if __name__=="__main__":
    main()
