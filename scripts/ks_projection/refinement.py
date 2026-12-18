"""A fixed-N time refinement study; frozen degree, residual weights and fully coupled noise."""
import math
import time
import sys
from pathlib import Path
import numpy as np
import torch
from .physics import (sha,read,write,OUT,log,double,batch_force,full_force,shear,input_cloud)
from .panel import guarded,hash_array
from .controls import generator
from .adaptive import choose,project,vector_reference,summary
from .metrics import projected,projection_distance
from scripts.jcp_verify_refs import save_npz

DIR = OUT/"refinement_v1"
PLAN = DIR/"design.json"
# type, space, update batch. Rows and pilot both use 32.
METHODS = {
    "rbm8":("raw","a8",8), "rbm32":("raw","a8",32), "rbm128":("raw","a8",128),
    "p8d8":("pure","a8",8), "p32d8":("pure","a8",32),
    "c5m32":("pure","c5",32), "c7m32":("pure","c7",32),
    "a8full":("full","a8",32), "c7full":("full","c7",32),
    "a8guard":("guard","a8",32), "c7guard":("guard","c7",32),
    "a8local":("local","a8",32), "a8audit":("horizon","a8",32),
    "c7audit":("horizon","c7",32),
}
TAIL = ("rbm32","p32d8","a8full","a8guard","a8audit")


def design():
    cases = []
    def add(panel,n,reps,profile,kernel,law,s,m,delta,levels):
        for rep in range(reps):
            i = len(cases)
            cases.append(dict(key=f"t{i:03d}",rep=rep,panel=panel,n=n,sigma=s,mu=m,T=.02,
                delta=delta,initial_law=law,profile=profile,kernel=kernel,dim=3,
                steps=max(levels),levels=levels,initial=73100000+i,noise=73200000+i,
                rbm=73300000+i))
    core = [8,16,32,64,128,256,512,1024]
    add("round",2048,6,"gaussian","ks","ball",150.5,.73,.1,core)
    add("broken",2048,6,"tilted","ks","lobes",150.5,.73,.1,core)
    add("smooth",2048,6,"abc","plummer","ball",66.5,3.2,.2,core)
    for panel,profile,law in [("tail_round","gaussian","ball"),("tail_broken","tilted","lobes")]:
        add(panel,512,4,profile,"ks",law,150.5,.73,.1,[8,32,128,512,2048,4096])
    return dict(cases=cases,signs=[1,-1],code={k:sha(Path(__file__).with_name(k+".py"))
            for k in ("refinement","physics","field","fast","controls","anchors","adaptive","metrics","panel")},
            methods={k:list(v) for k,v in METHODS.items()},tail=list(TAIL),
            purpose="Numerical consistency and bias at fixed N, not a continuum, mean-field or "
                    "large-N benchmark. Comparison against matched all-pairs and finest available "
                    "all-pairs with nested increments, no data-driven tuning. Same Brownian "
                    "stream in both signs and every method. New independent paths. Cases with "
                    "different time grids are distinct and never pooled.",
            metrics="Per-run RMS terminal strong error. Axis and 32-direction finite projected "
                    "W2 against matched and finest levels. Exact all-pairs difference on adjacent "
                    "levels. The literal full-force projections have no batch variance, and "
                    "are diagnostics of the bias of finite rank, not candidate speedups.",
            weights="A8 and C7 denote centered axial degree 8 and whitened Cartesian degree 7. "
                    "Pure gives PB. Guard gives PB + K/(N+K) (I-P)B. Horizon uses independent "
                    "pilot batch 32 and L=32 exact rows to choose max(guard,K D/(K D+V)), "
                    "D=mean squared error of pilot projected field on those rows, "
                    "V=mean squared norm of unprojected pilot residual. Local uses D/(D+V) "
                    "without guard. These are plug-ins for diagnostics, not unbiased oracles.",
            streams="PCG64 at the finest step and block sums for coarsening. Reuse the same "
                    "seed (prefix, not block summation) for permutations at each step count. "
                    "Independent pilot RNG seed rbm+1100000. Diagnostic terms computed before "
                    "the update permutation. No endpoint reference used in a prediction.",
            software=dict(torch=str(torch.__version__),numpy=np.__version__))


def coarsen(z,k):
    assert len(z)%k==0
    if len(z)==k:
        return z
    ratio = len(z)//k
    u = z.reshape(k,ratio,*z.shape[1:]).sum(1)/np.sqrt(ratio)
    np.testing.assert_allclose(u.sum(0)/np.sqrt(k),z.sum(0)/np.sqrt(len(z)),atol=3e-13,rtol=0)
    return u


def propagate(x,z,c,name):
    mode,space,m = METHODS[name]
    p = double(x).clone()
    n,k = len(x),len(z)
    dt = c["T"]/k
    s = math.sqrt(2*c["mu"]*dt)
    rng = generator(c["rbm"])
    pilot = generator(c["rbm"]+1100000)
    assert n%m==0 and n>=128
    hist = []
    guard = k/(k+n)
    for w in double(z):
        shear(p,c["sigma"]*dt,c["profile"])
        if mode in ("horizon","local"):
            _,alpha,h = choose(p,c,pilot,(space,),k if mode=="horizon" else 1,32,32,m,"rows")
            if mode=="horizon":
                alpha = alpha.clamp_min(guard)
            hist.append(torch.stack([alpha,h[0],h[1]]))
        if mode=="full":
            b = full_force(p,c["delta"],c["kernel"])
        else:
            perm = torch.randperm(n,device=p.device,generator=rng)
            b = batch_force(p,perm,m,c["delta"],c["kernel"])
        if mode=="raw":
            f = b
        else:
            f = project(p,b,space)
            if mode=="guard":
                f = f+guard*(b-f)
            if mode in ("horizon","local"):
                f = f+alpha*(b-f)
        p = p+dt*c["g"]*f+s*w
    y = p.cpu().numpy()
    assert np.isfinite(y).all()
    diag = {}
    if hist:
        v = torch.stack(hist).cpu().numpy()
        assert np.isfinite(v).all() and v[:,0].min()>=0 and v[:,0].max()<=1.
        diag = dict(weight=float(v[:,0].mean()),weight_min=float(v[:,0].min()),
                    weight_max=float(v[:,0].max()),D=float(v[:,1].mean()),V=float(v[:,2].mean()))
    elif mode=="guard":
        diag["weight"] = guard
    return y,diag


def metric(y,r,fine,sw_r,sw_fine):
    z = projected(y,3)
    def compare(a):
        d = y-a
        return np.sqrt((d*d).sum()/len(d)),np.sqrt(np.mean((np.sort(y[:,0])-np.sort(a[:,0]))**2))
    path,ax = compare(r)
    path_fine,ax_fine = compare(fine)
    sw = projection_distance(z,sw_r,3)
    swfine = projection_distance(z,sw_fine,3)
    assert max(ax,np.sqrt(3)*sw)<=path+1.e-10
    assert max(ax_fine,np.sqrt(3)*swfine)<=path_fine+1.e-10
    return dict(path=path,axis=ax,sw=sw,fine_path=path_fine,fine_axis=ax_fine,fine_sw=swfine,
                dx=float((y-r)[:,0].mean()),fine_dx=float((y-fine)[:,0].mean()))


def arms(c):
    return list(TAIL) if c["panel"].startswith("tail") else list(METHODS)


def case(c,ph):
    dest = DIR/(c["key"]+("_plus" if c["g"]>0 else "_minus")+".json")
    cloud = dest.with_suffix(".npz")
    if dest.exists():
        rec = read(dest)
        assert rec["protocol"]==ph and rec["sha256"]==sha(cloud)
        return dest
    x,z = input_cloud(c)
    start = time.perf_counter()
    info = {k:c[k] for k in ["key","panel","n","rep","g","sigma","mu","profile","kernel","delta"]}
    result,rows,diag = {},[],[]
    for k in reversed(c["levels"]):
        w = coarsen(z,k)
        y,imb = vector_reference(x,w,c,c["g"])
        result[f"ref_{k}"] = y
        r = projected(y,3)
        if k==len(z):
            fine = y
            swfine = r
            last = None
        diag.append(dict(level=k,noise=hash_array(w),centroid_imbalance=imb,
                     adjacent=None if last is None else np.linalg.norm(y-last)/np.sqrt(len(y))))
        last = y
        rows.append(dict(**info,level=k,method="reference",**metric(y,y,fine,r,swfine)))
        for method in arms(c):
            pred,meta = propagate(x,w,c,method)
            result[f"{method}_{k}"] = pred
            rows.append(dict(**info,level=k,method=method,**meta,**metric(pred,y,fine,r,swfine)))
        log("REFINE",dest.stem,k,round(time.perf_counter()-start,1))
    save_npz(cloud,result)
    write(dest,dict(protocol=ph,sha256=sha(cloud),initial=hash_array(x),diagnostics=diag,
                    rows=rows,seconds=time.perf_counter()-start))
    return dest


def run():
    torch.set_num_threads(1)
    spec = design()
    if PLAN.exists():
        assert spec==read(PLAN)
    else:
        write(PLAN,spec)
    ph = sha(PLAN)
    log("REFINEMENT DESIGN",ph)
    files = {}
    for c in spec["cases"]:
        for g in spec["signs"]:
            path = case(dict(c,g=g),ph)
            files[path.name] = sha(path)
    write(DIR/"done.json",dict(protocol=ph,files=files))
    log("REFINEMENT DONE")


if __name__=="__main__":
    DIR.mkdir(exist_ok=True)
    guarded(run,"refine_lock",DIR)
