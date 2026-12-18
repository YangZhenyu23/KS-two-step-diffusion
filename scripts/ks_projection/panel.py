"""Locked physics panel distinct from the original grids and the tangent pilot.

The evaluator predicts from an initial sample and independent random draws.
Reference coordinates are never inputs of the force estimators.
"""
from pathlib import Path
import sys
import argparse
import time
import math
import os
import ctypes
import numpy as np
import torch
from .physics import OUT,ROOT,ORIGINAL,read,write,sha,export,log,full_force,double,shear,input_cloud
from .fast import project_fast
from .field import raw_simulate

PANEL = OUT/"panel_v1"
PLAN = PANEL/"plan.json"
SIGMA = (96.,174.,228.)
MU = (.43,2.72,6.6,14.7)
CORE = [(s,m) for s in SIGMA for m in MU]
PROBE = [4,11]
FIELDS = ("sigma","mu","kernel","g","delta","T","profile","dim","initial_law","steps","n")
CODE = ("physics","field","fast","panel")


def codefiles():
    return {k:sha(Path(__file__).with_name(k+".py")) for k in CODE}


def build():
    from scripts import cloud_overnight as ov
    from fullscale.grid import full_grid
    previous = {(c.sigma,c.mu) for c in full_grid()}
    for rows in (read(ORIGINAL/"protocol.json")["cases"],
             read(OUT.parent/"verification_v1/protocol.json")["cases"],
             read(OUT.parent/"round2_v1/plan.json")["design"],ov.confirm.probes(),
             ov.blind_design(),ov.boundary_design(),ov.transfer_design()):
        previous.update((v["sigma"],v["mu"]) for v in rows)
    assert not set(CORE).intersection(previous)
    cases = []
    def add(panel,cell,reps,n=32768,steps=32,T=.02,dim=3,kernel="ks",delta=.1,
            profile="gaussian",law="ball",magnitudes=(1,-1),deep=None,sigma=None,mu=None):
        s,m = CORE[cell]
        for rep in range(reps):
            j = len(cases)
            cases.append(dict(key=f"v{j:03d}",panel=panel,cell=cell,rep=rep,n=n,
                  steps=steps,levels=[steps]+(deep if deep and rep<4 else []),T=T,dim=dim,
                  kernel=kernel,delta=delta,profile=profile,initial_law=law,
                  magnitudes=list(magnitudes),sigma=s if sigma is None else sigma,
                  mu=m if mu is None else mu,initial=30701000+j,noise=30702000+j,
                  rbm=30703000+j,bridge=30704000+j*10,draw=30710000+j))
    # Fresh initial and Brownian samples per cell and replicate. Sign evaluations are paired.
    for i in range(12):
        deep = [64,128] if i in PROBE else ([64] if i in (1,10) else [])
        add("main",i,8,n=65536,deep=deep)
    for n in (4096,16384,131072):
        for i in PROBE:
            add("size",i,4,n=n)
    for i in PROBE:
        # Change one factor per block. The 2D disk uses an identically zero third coordinate.
        add("double",i,4,magnitudes=(2,-2))
        add("narrow",i,4,delta=.025)
        add("broad",i,4,delta=.2)
        add("long",i,4,T=.06,steps=64)
        add("gauss",i,4,law="gauss")
        add("lorentz",i,4,profile="lorentz")
        add("plummer",i,4,kernel="plummer")
        add("planar",i,4,dim=2,kernel="log")
        add("broken",i,4,law="lobes",profile="tilted")
    for i in (0,3,8,11):
        add("external",i,6,kernel="plummer",law="gauss",profile="lorentz")
    assert len(cases)==216 and len({c["key"] for c in cases})==len(cases)
    assert len(set(c["noise"] for c in cases))==len(cases)
    return dict(version=1,cases=cases,code=codefiles(),old=sha(ORIGINAL/"protocol.json"),
       trained="None. 8-cell response_validation_v1 is a development panel for this extension. "
               "No rows, labels or predictions from its held-out test are pooled with the new grid.",
       signs="g multiplies K(z) = 4 z (r^2-delta^2)/(r(r^2+delta^2)^2), K(0)=0. "
             "Positive g is outward at large distances. For Plummer K=4 z/(r^2+delta^2)^1.5. "
             "Planar K=4 z/(r^2+delta^2) on an initial disk, z3 fixed to zero.",
       main="32 steps, 12 parameter pairs x 8 paths, 65536 particles, 3D original KS, g=+1 and "
            "-1 separately. Primary comparison projection (m=8, total degree 8, scale 1, "
            "rank at most 50, empirical centering, no regularizer) vs RBM8 and RBM128. "
            "Same initial, Brownian increments, same time grid. Same partition as RBM8. "
            "Primary metric mean of per-run RMS terminal particle difference vs all-pairs on "
            "same path. Compare ratios of means, report wins per cell and nested dispersion. "
            "Do not use relative error vs a noisy reference from an independent path.",
       second="Also paired and independent projected transport and axial errors, full-cloud "
              "centroid and radius, shape, diagnostics for statistical floor, latency grid. "
              "Other batch sizes, degree and scalar controls, particle mesh, and nearest "
              "competitors are supplementary. Report failures. No speed claims from force "
              "counts, use measured time. Scoring uses equal weights within each panel.",
       reference="Nested Brownian bridges from 32 to 64 and to 128 at designated cells/paths. "
                 "Compare both fixed coarse predictions against refined reference and "
                 "matched-level predictions. Reference itself has finite time-step and N errors.",
       stress="All non-main panels are secondary, separate estimands. Additional datasets will "
              "use their own seeds and labels. No adaptation, no training on this panel.",
       diagnostic="The same model must report its failures on non-axisymmetric initial "
              "conditions and shear. An unrestricted spatial basis is a separate control.",
       rng="default_rng PCG64 for initial and Brownian noise. torch CUDA seeded permutation per "
           "step using the same random stream for all batch sizes. Separate seeds for physical "
           "trajectories. Sign and time steps are paired and never counted as independent.")


def freeze():
    PANEL.mkdir(parents=True,exist_ok=True)
    spec = build()
    if PLAN.exists():
        assert read(PLAN)==spec
    else:
        write(PLAN,spec)
    sim = sum(len(c["levels"])*len(c["magnitudes"]) for c in spec["cases"])
    seconds = sum(sum(c["levels"])*len(c["magnitudes"])*(c["n"]/1e5)**2*3.45
                  for c in spec["cases"])
    log("LOCKED",sha(PLAN),len(spec["cases"]),sim,round(seconds/3600,2),"estimated h")


def inputs(c):
    if c["dim"]==3:
        x,z = input_cloud(c)
    else:
        assert c["dim"]==2 and c["initial_law"]=="ball"
        n = c["n"]
        rng = np.random.default_rng(c["initial"])
        x = np.zeros((n,3))
        x[:,:2] = rng.normal(size=(n,2))
        x *= np.sqrt(rng.random((n,1)))/np.linalg.norm(x,axis=1,keepdims=True)
        z = np.random.default_rng(c["noise"]).standard_normal((c["steps"],n,3))
        z[:,:,2] = 0.
    return x,z


def levels(c,noise):
    for i,n in enumerate(c["levels"]):
        if i:
            prev = noise
            noise = np.empty((n,c["n"],3))
            v = np.random.default_rng(c["bridge"]+i).standard_normal(prev.shape)
            v[:,:,c["dim"]:] = 0.
            noise[0::2] = (prev+v)/np.sqrt(2)
            noise[1::2] = (prev-v)/np.sqrt(2)
            np.testing.assert_allclose((noise[0::2]+noise[1::2])/np.sqrt(2),prev,rtol=0,atol=1e-13)
        assert len(noise)==n
        yield n,noise


def public(c):
    return {k:c[k] for k in ("key","panel","cell","rep","n","sigma","mu","T","dim",
                                      "kernel","delta","profile","initial_law")}


def tag(c,g,k):
    return f'{c["key"]}_{"p" if g>0 else "m"}{abs(g)}_{k}'


def hash_array(a):
    import hashlib
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def direct_reference(x,z,c,g):
    dt = c["T"]/len(z)
    p = double(x).clone()
    q = math.sqrt(2*c["mu"]*dt)
    # Keep Gaussian data on CPU to avoid retaining all 128 steps on the laptop GPU.
    for w in z:
        shear(p,c["sigma"]*dt,c["profile"])
        p = p+g*dt*full_force(p,c["delta"],c["kernel"])+q*double(w)
    y = p.cpu().numpy()
    assert y.dtype==np.float64 and np.isfinite(y).all()
    expected = x[:,1:].mean(0)+q*z[:,:,1:].sum(0).mean(0)
    err = float(abs(y[:,1:].mean(0)-expected).max())
    assert err<1e-10
    if c["dim"]==2:
        assert np.all(y[:,2]==0)
    return y,err


def references():
    torch.set_num_threads(1)
    spec,ph = read(PLAN),sha(PLAN)
    assert spec["code"]==codefiles()
    folder = PANEL/"clouds"
    folder.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    files = {}
    for c in spec["cases"]:
        k0 = c["key"]
        marker = folder/(k0+".json")
        path = marker.with_suffix(".npz")
        if not marker.exists():
            x,z = inputs(c)
            data,stats = {},[]
            for k,row in levels(c,z):
                nh = hash_array(row)
                for g in c["magnitudes"]:
                    key = tag(c,g,k)
                    tick = time.perf_counter()
                    y,err = direct_reference(x,row,c,g)
                    sec = time.perf_counter()-tick
                    data[key] = y
                    stats.append(dict(key=key,steps=k,g=g,seconds=sec,imbalance=err,
                                      noise=nh,cloud=hash_array(y)))
                    log("REF",key,round(sec,2),round(time.perf_counter()-t0))
            with path.with_suffix(".npz.tmp").open("wb") as f:
                np.savez(f,**data)
            path.with_suffix(".npz.tmp").replace(path)
            write(marker,dict(protocol=ph,initial=hash_array(x),sha256=sha(path),rows=stats))
        info = read(marker)
        assert info["protocol"]==ph and info["sha256"]==sha(path)
        files[marker.name] = sha(marker)
    write(PANEL/"refs_done.json",dict(protocol=ph,files=files,torch=str(torch.__version__),
          gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,numpy=np.__version__))
    log("PANEL REFERENCES DONE")


def guarded(fn,name,folder=PANEL):
    if os.name=="nt":
        import msvcrt
        lock = (folder/(name+".tmp")).open("a+b")
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        fn()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            lock.close()


if __name__=="__main__":
    mode = sys.argv[1]
    if mode=="freeze":
        freeze()
    elif mode=="refs":
        guarded(references,"ref_lock")
    else:
        raise ValueError(mode)
