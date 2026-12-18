"""Synchronized laptop-GPU query benchmark after reference generation.

An implementation comparison, not a lower bound on optimized inference cost.
All inputs are on host. Both raw and calibrated calls return host float32 clouds.
"""
from pathlib import Path
import sys
import time
import math
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_verify_refs import OUT, N, read, sha, write, base, old


def query(c,coeff,x,net,name):
    import torch
    from fullscale.model import sample_two_param
    steps,calibrate = name.split("_")
    s,m = c["sigma"],c["mu"]
    if steps=="MF":
        y = sample_two_param(net,x,s,m).numpy()
    else:
        k = int(steps)
        p = x.to(device="cuda",dtype=torch.float64)
        dt = .02/k
        scale = math.sqrt(2*m*dt)
        for _ in range(k):
            p[:,0] += dt*s*torch.exp(-p[:,1].square()-p[:,2].square())
            p += scale*torch.randn_like(p)
        y = p.float().cpu().numpy()
    if calibrate=="raw":
        return y
    # Coefficients and Gauss-Legendre rule can be cached. No query targets cached.
    v,w = QUAD
    d = 1+4*m*.02*np.arange(16)[:,None]/16
    free = s*.02*((np.exp(-(1-v**2)/d)/d)@w).mean()
    row = base.design([c])[0]
    goal = row@coeff["B4"]
    goal[0] = free+row@coeff["A4_x"]
    goal[3] = np.sqrt(.6+.12*m)*np.exp(goal[3])
    y = y.astype(float)
    y -= np.mean(y,axis=0)
    r = np.sqrt(np.einsum("ij,ij->",y,y)/N)
    y *= goal[3]/r
    y += goal[:3]
    return y.astype(np.float32)


nodes,weights = np.polynomial.legendre.leggauss(64)
v = (nodes+1)/2
QUAD = v,1.5*weights*v**2


def main():
    import torch
    from fullscale import train
    from scripts.jcp_verify_scores import variants
    torch.set_num_threads(1)
    torch.manual_seed(1776)
    plan = read(OUT/"protocol.json")
    prior = read(old.OUT/"plan.json")
    assert sha(old.checkpoint(88))==prior["weights"]["88"]
    net,payload = train.load_two(old.checkpoint(88),"cuda")
    coeff = {k:np.array(b) for k,b in prior["coefficients"].items()}
    cells = plan["cases"][::2]
    init = []
    for c in cells:
        with np.load(OUT/"plus"/(c["key"]+".npz")) as f:
            x = torch.from_numpy(f["initial"])
            init.append(x)
            y = query(c,coeff,x,net,"MF_A4")
            old_y = variants(f["mf88"].astype(float),c)["A4"]
            np.testing.assert_allclose(y,old_y,atol=4e-5,rtol=0)
    labels = [a+"_"+b for a in ["MF","4","32"] for b in ["raw","A4"]]
    rng = np.random.default_rng(12345)
    data = {name:[] for name in labels}
    for j in range(6):
        for i in rng.permutation(len(cells)):
            c = cells[i]
            for name in rng.permutation(labels):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y = query(c,coeff,init[i],net,name)
                torch.cuda.synchronize()
                ms = 1000*(time.perf_counter()-t0)
                assert y.shape==(N,3) and y.dtype==np.float32 and np.isfinite(y).all()
                if name.endswith("_A4"):
                    np.testing.assert_allclose(y.mean(0,dtype=float),c["targets_xyzr"]["A4"][:3],
                                               rtol=0,atol=3e-7)
                if j:
                    data[name].append(dict(ms=ms,key=c["key"],repeat=j))
    result = {name:dict(zip(["p10","median","p90"],np.percentile([r["ms"] for r in rows],[10,50,90])))
              for name,rows in data.items()}
    print(result)
    write(OUT/"timing.json",dict(protocol=sha(OUT/"protocol.json"),script=sha(Path(__file__)),
          gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
          design="One initial per condition on host, plus seed 88, 12 warmup and 60 timed "
                 "queries each, randomized interleaving, synchronized, output float32 host. "
                 "MF uses original sample_two_param. No-force 4/32 steps use FP64 GPU and "
                 "direct Gaussian draws of the same law as scored simulation. Calibration "
                 "includes x quadrature using cached nodes, regression and float64 CPU moments.",
          latency_ms=result,raw=data))


if __name__=="__main__":
    main()
