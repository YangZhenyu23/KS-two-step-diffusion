"""Exploratory partial projection with an independent pilot and a finite-horizon defect weight."""
import math,time
from pathlib import Path
import torch
import numpy as np
from .physics import sha,read,write,export,OUT,log,shear,batch_force,full_force,double
from .anchors import project,selected
from .controls import generator


def norm(z):
    return z.square().sum()/len(z)


def choose(p,c,rng,spaces,horizon,l,pilot,update,mode):
    # Independent of the update permutation conditional on positions.
    n = len(p)
    order = torch.randperm(n,device=p.device,generator=rng)
    a = batch_force(p,order,pilot,c["delta"],c["kernel"])
    if mode=="rows":
        ix = torch.randperm(n,device=p.device,generator=rng)[:l]
        exact = selected(p,ix,c["delta"],c["kernel"])
    elif mode=="pair":
        b = batch_force(p,torch.randperm(n,device=p.device,generator=rng),
                        pilot,c["delta"],c["kernel"])
    elif mode=="oracle":
        exact = full_force(p,c["delta"],c["kernel"])
    else:
        raise ValueError(mode)
    # Fixed-space conditional variance rescales by (N-m)/(m-1).
    ratio = ((n-update)/(update-1))/((n-pilot)/(pilot-1))
    signal,variance = [],[]
    for space in spaces:
        pa = project(p,a,space)
        if mode=="rows":
            # E_H D = ||(I-P) F||^2 + ||P(F-a)||^2. Upper proxy, not unbiased for bias^2.
            D = norm(exact-pa[ix])
            V = ratio*norm(a-pa)
        elif mode=="pair":
            pb = project(p,b,space)
            D = ((a-pa)*(b-pb)).sum()/n
            V = .5*ratio*norm((a-pa)-(b-pb))
        elif mode=="oracle":
            pf = project(p,exact,space)
            D = norm(exact-pf)
            V = ratio*norm((a-pa)-(exact-pf))
        signal.append(D)
        variance.append(V)
    sig = torch.stack(signal)
    var = torch.stack(variance)
    which = 0 if len(spaces)==1 else int(sig.argmin().item())
    # No test-dependent constants. Fall back to the raw method on a 0/0 event.
    A = sig[which].clamp_min(0.)
    V = var[which].clamp_min(0.)
    denom = horizon*A+V
    weight = torch.where(denom>0,horizon*A/denom,torch.ones_like(denom))
    return spaces[which],weight,torch.stack([*signal,*variance,weight])


def simulate(x,z,c,spaces=("a8",),m=32,mode="rows",l=32,pilot=32,kappa="horizon",
             recordings=False):
    p = double(x).clone()
    noise = double(z)
    dt = c["T"]/len(z)
    h = math.sqrt(2*c["mu"]*dt)
    rng = generator(c["rbm"])
    probes = generator(c["rbm"]+1100000)
    hist,choices = [],[]
    assert len(p)%m==0 and len(p)%pilot==0 and len(p)>max(m,pilot) and 1<=l<=len(p)
    for w in noise:
        shear(p,c["sigma"]*dt,c["profile"])
        if mode in ("raw","pure","projected_full","exact"):
            space = spaces[0]
        else:
            k = 1 if kappa=="local" else len(z)
            space,alpha,detail = choose(p,c,probes,spaces,k,l,pilot,m,mode)
            if recordings:
                hist.append(detail)
                choices.append(spaces.index(space))
        if mode in ("projected_full","exact"):
            b = full_force(p,c["delta"],c["kernel"])
        else:
            perm = torch.randperm(len(p),device=p.device,generator=rng)
            b = batch_force(p,perm,m,c["delta"],c["kernel"])
        if mode in ("raw","exact"):
            f = b
        else:
            proj = project(p,b,space)
            f = proj if mode in ("pure","projected_full") else proj+alpha*(b-proj)
        p = p+c["g"]*dt*f+h*w
    y = p.cpu().numpy()
    assert np.isfinite(y).all()
    if recordings and hist:
        return y,np.column_stack([np.array(choices),torch.stack(hist).cpu().numpy()])
    return y,None


def summary(hist):
    if hist is None:
        return {}
    k = (hist.shape[1]-2)//2
    ch = hist[:,0].astype(int)
    rows = np.arange(len(hist))
    a = hist[rows,ch+1]
    v = hist[rows,ch+1+k]
    return dict(weight=hist[:,-1].mean(),cart=ch.mean(),a=a.mean(),v=v.mean(),
                nonpositive=float((a<=0).mean()),first=hist[0,-1],last=hist[-1,-1])


def vector_reference(x,z,c,g):
    # The ABC flow transports all three coordinates. Include its displacement in
    # the centroid check instead of applying the transverse-shear invariant.
    p = double(x).clone()
    dt = c["T"]/len(z)
    scale = math.sqrt(2*c["mu"]*dt)
    expected = p.mean(0)
    for w in double(z):
        initial = p.mean(0)
        shear(p,c["sigma"]*dt,c["profile"])
        expected = expected+(p.mean(0)-initial)+scale*w.mean(0)
        p = p+dt*g*full_force(p,c["delta"],c["kernel"])+scale*w
    err = float((p.mean(0)-expected).abs().max().item())
    assert err<1.e-10
    return p.cpu().numpy(),err


if __name__=="__main__":
    from .panel import inputs,direct_reference
    torch.set_num_threads(1)
    trial = [
        ("rbm8",dict(mode="raw",m=8)),
        ("rbm32",dict(mode="raw")),
        ("rbm128",dict(mode="raw",m=128)),
        ("p8d8",dict(mode="pure",m=8)),
        ("p32d8",dict(mode="pure")),
        ("p32cart3",dict(mode="pure",spaces=("c3",))),
        ("p32cart5",dict(mode="pure",spaces=("c5",))),
        ("p32cart7",dict(mode="pure",spaces=("c7",))),
        ("local",dict(kappa="local")),
        ("audit",dict()),
        ("pair",dict(mode="pair")),
        ("multi",dict(spaces=("a8","c5"))),
        ("multi7",dict(spaces=("a8","c7"))),
        ("multi8",dict(spaces=("a8","c5"),m=8,pilot=8,l=16)),
        ("multi128",dict(spaces=("a8","c5"),m=128,pilot=32,l=32)),
    ]
    rows = []
    for i,(law,profile) in enumerate([("ball","gaussian"),("lobes","gaussian"),
                                    ("ball","tilted"),("lobes","tilted"),("ball","abc")]):
        for j,mu in enumerate([.7,8.1]):
            k = 2*i+j
            c = dict(n=8192,sigma=161.,mu=mu,T=.02,delta=.1,steps=32,dim=3,kernel="ks",
                     g=1 if j==0 else -1,profile=profile,initial_law=law,
                     initial=62100000+k,noise=62200000+k,rbm=62300000+k)
            x,z = inputs(c)
            y,err = (vector_reference if profile=="abc" else direct_reference)(x,z,c,c["g"])
            detail = []
            for name,kw in trial:
                t0 = time.perf_counter()
                pred,hist = simulate(x,z,c,**kw,recordings=True)
                seconds = time.perf_counter()-t0
                distance = np.sqrt(((y-pred)**2).sum()/len(y))
                row = dict(name=name,law=law,profile=profile,mu=mu,g=c["g"],seconds=seconds,
                           path=distance,**summary(hist))
                rows.append(row)
                detail.append(round(1e3*distance,3).item())
            export(OUT/"adaptive_pilot.csv",rows)
            log(i,j,detail)
    log("ADAPTIVE PILOT DONE")
