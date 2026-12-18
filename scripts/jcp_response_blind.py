"""Locked independent evaluation of the one-sign response fit.

Run --freeze before any simulation. --run consumes the frozen plan and uses
a single GPU. The 32- and 64-step references are scored on their own grids.
"""
from pathlib import Path
import argparse
import itertools
import os
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_response import ROOT, WORK, OUT, T, base, basis, training_row, response, read, write, sha
from scripts.jcp_verify_paths import projections, qdist
from scripts.jcp_verify_refs import old,log

FOLDER = OUT.parent/"response_validation_v1"
N = 32768
GROUPS = [(s,m) for s in (181.,223.) for m in (.8,3.1,6.2,12.1)]
STRESS = [(223.,.8),(223.,12.1)]
MODES = ("free","frozen4","endpoint","no_advection","small","tangent","rbm32")
PROTOCOL = FOLDER/"protocol.json"


def endpoint_design(p,s,m):
    fx,a,y,z = basis(p,T,s*T,m)
    # Allow a net axial shift. No Jacobian propagation or hidden path features.
    beta = s*T/np.sqrt(1+10*m*T+(s*T)**2)
    b = 1-1/(1+10*m*T)
    fx = np.column_stack([fx,*[np.full(len(p),beta*q)
                           for q in (1.,b,b*b,beta**2,b*beta**2,b*b*beta**2)]])
    return fx,a,y,z


def fit_endpoint():
    gram,rhs = 0.,0.
    for row in base.load("round6_v1/training_moments.csv"):
        x,y,s,m,z = training_row(row,4096)
        p = x.astype(float)
        for a in z:
            p[:,0] += .005*s*np.exp(-p[:,1]**2-p[:,2]**2)
            p += np.sqrt(.01*m)*a
        fx,a,r,t = endpoint_design(p,s,m)
        n = fx.shape[1]
        grid = np.zeros((len(p),3,n+a.shape[1]))
        grid[:,0,:n] = fx
        grid[:,1,n:] = a*r[:,None]
        grid[:,2,n:] = a*t[:,None]
        g = grid.reshape(len(p)*3,-1)
        gram += g.T@g
        rhs += g.T@(y-p).ravel()
    return np.linalg.solve(gram+1e-5*np.diag(np.diag(gram)),rhs)


def endpoint(p,s,m,coef):
    fx,a,y,z = endpoint_design(p,s,m)
    n = fx.shape[1]
    v = a@coef[n:]
    return np.column_stack([fx@coef[:n],y*v,z*v])


def freeze():
    from scripts import cloud_overnight as ov
    from fullscale.grid import full_grid
    parent = read(OUT/"protocol.json")
    previous = {(c.sigma,c.mu) for c in full_grid()}
    for group in (parent["cases"],read(base.ROOT/"round2_v1/plan.json")["design"],
                  ov.confirm.probes(),ov.blind_design(),ov.boundary_design(),ov.transfer_design()):
        previous.update((c["sigma"],c["mu"]) for c in group)
    assert not previous.intersection(GROUPS)
    pilot = read(WORK/"models.json")
    assert pilot["code"]==sha(ROOT/"scripts/jcp_response.py")
    code = ["scripts/jcp_response.py","scripts/jcp_response_blind.py","scripts/jcp_verify_paths.py",
            "scripts/ks_fp64_force.py","fullscale/generate.py","scripts/jcp_paired_refs.py",
            "scripts/independent_centroid_audit.py"]
    designs = []
    # h = T_test/.02. The exact time change multiplies all three coefficients by h.
    for i,(s,m) in enumerate(GROUPS):
        for h in ([1.,.5,2.] if (s,m) in STRESS else [1.]):
            for rep in range(4):
                j = len(designs)
                designs.append(dict(key=f"c{j:03}",sigma=s,mu=m,h=h,rep=rep,cell=i,
                                    magnitudes=[1,-1,2,-2] if h==1 else [1,-1],
                                    deep=(h==1 and (s,m) in STRESS),initial=24300000+j,
                                    noise=24400000+j,bridge=24500000+j,rbm=24600000+j))
    spec = dict(N=N,delta=.1,train_sign=1,T=T,train_level=4,train_cells=45,
                training_hash=sha(base.ROOT/"round6_v1/training_moments.csv"),
                parent=sha(OUT/"protocol.json"),pilot=sha(WORK/"models.json"),
                models=pilot["models"],endpoint=fit_endpoint().tolist(),cases=designs,
                code={k:sha(ROOT/k) for k in code},modes=list(MODES),
                reference="FP64 all pairs, 32 steps for all, 64 on two h=1 points for g=+/-1. "
                "Paired Brownian bridge and initial particles across signs, responses and RBM. "
                "No training label from minus, from test or from a fine time grid.",
                primary="h=1, g=+1 and g=-1 separately, 8 points x 4 paired paths each. "
                "Per path terminal RMS position error relative to same-noise, same-step "
                "all-pairs, then equally average over paths and cells. Contrast tangent "
                "vs free and tangent vs frozen4. Count wins by cell and report both signs.",
                secondary="No-advection, direct endpoint fit, small dictionary, random batches "
                "32 with full-pair normalization. Independent reference distribution compares "
                "rep i to rep (i xor 1) via 16 projected empirical W2 directions, also axial. "
                "Replicated reference-to-reference noise scale. Same-trajectory axial W2 "
                "and centroid. Stress tests double magnitude or vary horizon separately. "
                "No inference on independent sample count from neurons, directions or particles.",
                deep="32-step predictions frozen and rescored on coupled 64, separately "
                "evaluate 64 response and free. Only two points. No continuum claim.")
    FOLDER.mkdir(exist_ok=True)
    if PROTOCOL.exists():
        assert read(PROTOCOL)==spec
    else:
        write(PROTOCOL,spec)
    log("LOCKED",sha(PROTOCOL),len(designs),"path settings")


def input_data(c,spec):
    from fullscale.generate import unit_ball
    x = unit_ball(spec["N"],c["initial"])
    n = np.random.default_rng(c["noise"]).standard_normal((32,len(x),3))
    return x,n


def refined(n,seed):
    b = np.random.default_rng(seed).standard_normal(n.shape)
    z = np.empty((64,*n.shape[1:]))
    z[0::2] = (n+b)/np.sqrt(2.)
    z[1::2] = (n-b)/np.sqrt(2.)
    np.testing.assert_allclose((z[0::2]+z[1::2])/np.sqrt(2.),n,atol=1e-13,rtol=0)
    return z


def rbm(x,s,m,noise,strength,seed,b=32):
    """Random reshuffling without replacement, including all b-1 partners."""
    import torch
    p = torch.as_tensor(x,dtype=torch.float64,device="cuda")
    z = torch.as_tensor(noise,dtype=p.dtype,device=p.device)
    dt = T/len(noise)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    assert len(x)%b==0
    for w in z:
        p[:,0] += s*dt*torch.exp(-p[:,1].square()-p[:,2].square())
        idx = torch.randperm(len(x),device="cuda",generator=generator)
        q = p[idx].reshape(-1,b,3)
        diff = q[:,:,None,:]-q[:,None,:,:]
        r2 = (diff*diff).sum(-1)
        factor = (r2-.01)/(torch.sqrt(r2.clamp_min(1e-30))*(r2+.01).square())
        coef = 4*strength*dt*(len(x)-1)/(len(x)*(b-1))
        updates = (diff*factor.unsqueeze(-1)).sum(2).reshape(-1,3)
        p[idx] += coef*updates
        p += np.sqrt(2*m*dt)*w
    return p.cpu().numpy()


def rbm_check():
    from scripts.ks_fp64_force import simulate
    rng = np.random.default_rng(332239)
    x = rng.standard_normal((128,3))
    z = rng.standard_normal((8,128,3))
    checks = []
    for sign in (-1,1):
        y = rbm(x,91,4.6,z,sign,555,b=len(x))
        other = simulate(x,91,4.6,z,sign*16*np.pi)
        checks.append(float(abs(y-other).max()))
    assert max(checks)<1e-6
    return checks


def summarize_one(pred,ref,indep):
    q = projections(indep)
    axial0,axial1 = np.sort(ref[:,0]),np.sort(indep[:,0])
    rows = []
    for name,y in dict(reference=ref,**pred).items():
        e = y-ref
        v = np.sort(y[:,0])
        rows.append(dict(model=name,path=np.sqrt(np.mean(np.sum(e*e,axis=1))),
                         dx=e[:,0].mean(),mean_vector=np.linalg.norm(e.mean(0)),
                         qcross=qdist(projections(y),q),
                         xcross=np.sqrt(np.mean((v-axial1)**2)),
                         xpaired=np.sqrt(np.mean((v-axial0)**2))))
    return rows


def responses(c,x,z,spec):
    s,m = c["sigma"]*c["h"],c["mu"]*c["h"]
    d = {}
    for name,model in spec["models"].items():
        p,d[name] = response(x,s,m,z,np.array(model["coef"]),model["compact"],model["advect"])
    coarse = z.reshape(4,8,len(x),3).sum(1)/np.sqrt(8.)
    _,d["frozen4"] = response(x,s,m,coarse,np.array(spec["models"]["tangent"]["coef"]))
    d["endpoint"] = endpoint(p,s,m,np.array(spec["endpoint"]))
    return p,d


def run_pair(spec,cases,ph):
    from scripts.ks_fp64_force import simulate
    from scripts.jcp_verify_refs import save_npz
    start = time.perf_counter()
    marker = FOLDER/(cases[0]["key"]+".json")
    path = marker.with_suffix(".npz")
    if marker.exists():
        state = read(marker)
        assert state["sha256"]==sha(path) and state["protocol"]==ph
        return
    data = {}
    predictions = {}
    ref_times = []
    for c in cases:
        x,z = input_data(c,spec)
        s,m = c["sigma"]*c["h"],c["mu"]*c["h"]
        k = c["key"]
        p,d = responses(c,x,z,spec)
        if c["deep"]:
            fine = refined(z,c["bridge"])
            pf,df = response(x,s,m,fine,np.array(spec["models"]["tangent"]["coef"]))
        for g in c["magnitudes"]:
            a = g*c["h"]
            t = time.perf_counter()
            y = simulate(x,s,m,z,16*np.pi*a)
            ref_times.append(time.perf_counter()-t)
            data[f"{k}_{g}_32"] = y
            np.testing.assert_allclose(y[:,1:].mean(0,dtype=float),p[:,1:].mean(0),atol=1e-6,rtol=0)
            pred = dict(free=p,**{name:p+a*shift for name,shift in d.items()})
            pred["rbm32"] = rbm(x,s,m,z,a,c["rbm"])
            assert set(pred)==set(MODES)
            predictions[k,g,32] = pred
            if c["deep"] and abs(g)==1:
                t = time.perf_counter()
                yf = simulate(x,s,m,fine,16*np.pi*a)
                ref_times.append(time.perf_counter()-t)
                data[f"{k}_{g}_64"] = yf
                predictions[k,g,64] = dict(free32=p,tangent32=pred["tangent"],free=pf,tangent=pf+a*df)
            log("REFERENCE",k,g,round(time.perf_counter()-start,1))
    rows = []
    for i,c in enumerate(cases):
        assert cases[i^1]["rep"]==(c["rep"]^1)
        for g in c["magnitudes"]:
            for level in ([32,64] if c["deep"] and abs(g)==1 else [32]):
                ref = data[f"{c['key']}_{g}_{level}"].astype(float)
                other = data[f"{cases[i^1]['key']}_{g}_{level}"].astype(float)
                metrics = summarize_one(predictions[c["key"],g,level],ref,other)
                rows.extend(dict(key=c["key"],cell=c["cell"],sigma=c["sigma"],mu=c["mu"],rep=c["rep"],
                                 h=c["h"],g=g,level=level,**r) for r in metrics)
    save_npz(path,data)
    write(marker,dict(protocol=ph,sha256=sha(path),rows=rows,
                      ref_seconds=ref_times,seconds=time.perf_counter()-start))
    log("PAIR",cases[0]["key"],len(rows),round(time.perf_counter()-start,2))


def run():
    import torch
    torch.set_num_threads(1)
    spec = read(PROTOCOL)
    ph = sha(PROTOCOL)
    assert all(sha(ROOT/k)==v for k,v in spec["code"].items())
    assert spec["pilot"]==sha(WORK/"models.json")
    assert spec["training_hash"]==sha(base.ROOT/"round6_v1/training_moments.csv")
    checks = rbm_check()
    log("RUN",ph,checks)
    cases = spec["cases"]
    files = {}
    for i in range(0,len(cases),2):
        run_pair(spec,cases[i:i+2],ph)
        name = cases[i]["key"]+".json"
        files[name] = sha(FOLDER/name)
    write(FOLDER/"done.json",dict(protocol=ph,files=files,rbm_full=checks,
                       gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__)))
    log("BLIND DONE")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","run"])
    args = parser.parse_args()
    if args.action=="freeze":
        freeze()
    else:
        import ctypes
        if os.name=="nt":
            import msvcrt
            lock = (FOLDER/"run.tmp").open("a+b")
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            run()
        finally:
            if os.name=="nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
                lock.close()
