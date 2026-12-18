"""Explore a rotation-equivariant tangent response from paired coarse endpoints.

All coordinates are ordered (x,y,z). The shear is applied before the drift.
Fit ONLY the original positive 45 four-step clouds with matched free noise.
"""
from pathlib import Path
import sys
import time
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.jcp_verify_refs import OUT, base, sha, read, write, N
from fullscale.grid import DATA

WORK = OUT/"response_pilot"
T = .02


def brownian(c,n=N):
    # Matches the 4 -> 8 -> 16 -> 32 bridge construction but uses no torch.
    rng = np.random.RandomState(c["noise"])
    inc = [rng.normal(size=(n,3)) for _ in range(4)]
    for k in (8,16,32):
        rng = np.random.default_rng(c["bridge"+str(k)])
        fine = []
        for a in inc:
            b = rng.standard_normal(a.shape)
            fine.extend(((a+b)/np.sqrt(2),(a-b)/np.sqrt(2)))
        inc = fine
    return inc


def basis(p,elapsed,strength,mu,compact=False):
    # p is the free cloud *after* the current shear and *before* its noise.
    # elapsed excludes this step's noise, strength includes its shear.
    scale2 = 1+10*mu*elapsed
    root = np.sqrt(scale2)
    x = (p[:,0]-p[:,0].mean())/root
    y = p[:,1]/root
    z = p[:,2]/root
    b = 1-1/scale2
    s = strength/np.sqrt(scale2+strength**2)
    r = 1/(1+x*x+y*y+z*z)
    w = r*np.sqrt(r)/scale2
    u = x*np.sqrt(r)
    v = (y*y+z*z)*r
    # parity is enforced under simultaneous x and sigma reversal.
    even = [w,w*r,w*r*r,w*b,w*r*b,w*s*s,w*s*u,w*s*s*v]
    axial = [w*s,w*s*r,w*s*v,w*s*b]
    if not compact:
        even += [w*r**3,w*r*r*b,w*b*b,w*r*b*b,w*r*s*u,w*v*s*u,
                 w*s*u*b,w*s*s*r,w*s*s*b,w*s*s*v*b,w*s**3*u,w*s**4]
        axial += [w*s*r*r,w*s*v*v,w*s*v*r,w*s**3,w*s*r*b,w*s*v*b,
                  w*s**3*v,w*s*b*b]
    a = np.column_stack(even)
    return np.column_stack([x[:,None]*a,*axial]),a,y,z


def centered(a):
    return a-a.mean(axis=0)


def response(x,sigma,mu,inc,coef=None,compact=False,advect=True):
    """Return free positions and either the tangent design or fitted displacement."""
    dt = T/len(inc)
    p = x.astype(float,copy=True)
    d = None
    for i,noise in enumerate(inc):
        a = dt*sigma*np.exp(-p[:,1]**2-p[:,2]**2)
        if d is not None and advect:
            t = -2*a
            if coef is None:
                d[:,0] += (t*p[:,1])[:,None]*d[:,1] + (t*p[:,2])[:,None]*d[:,2]
            else:
                d[:,0] += t*(p[:,1]*d[:,1]+p[:,2]*d[:,2])
        p[:,0] += a
        fx,fy,y,z = basis(p,i*dt,sigma*(i+1)*dt,mu,compact)
        nx = fx.shape[1]
        if coef is None:
            if d is None:
                d = np.zeros((len(p),3,nx+fy.shape[1]))
            d[:,0,:nx] += dt*centered(fx)
            d[:,1,nx:] += dt*centered(y[:,None]*fy)
            d[:,2,nx:] += dt*centered(z[:,None]*fy)
        else:
            if d is None:
                d = np.zeros_like(p)
            radial = fy@coef[nx:]
            d += dt*centered(np.column_stack([fx@coef[:nx],y*radial,z*radial]))
        p += np.sqrt(2*mu*dt)*noise
    return p,d


def training_row(row,n_train):
    path = DATA/"clouds"/(row["key"]+".npz")
    with np.load(path) as f:
        x,y = f["initial"],f["reference"]
        meta = json.loads(f["meta"].item())
    import hashlib
    assert hashlib.sha256(y.tobytes()).hexdigest()==row["ref4_sha256"]
    idx = np.random.default_rng(987641+int(meta["noise_seed"])).choice(N,n_train,replace=False)
    rng = np.random.RandomState(int(meta["noise_seed"]))
    inc = [rng.standard_normal((N,3))[idx] for _ in range(4)]
    return x[idx],y[idx],float(row["sigma"]),float(row["mu"]),inc


def fit(n_train=4096,compact=False,advect=True,ridge=1e-5):
    """Column-scale ridge using a fixed number of paired samples per cell."""
    rows = base.load("round6_v1/training_moments.csv")
    assert len(rows)==45 and [r["key"] for r in rows]==read(OUT/"protocol.json")["training"]
    gram,rhs,scale = 0.,0.,0.
    for i,row in enumerate(rows):
        x,target,s,m,inc = training_row(row,n_train)
        p,d = response(x,s,m,inc,compact=compact,advect=advect)
        design = d.reshape(-1,d.shape[2])
        if i==0:
            _,test = response(x,s,m,inc,np.arange(d.shape[2]),compact,advect)
            np.testing.assert_allclose(test,d@np.arange(d.shape[2]),atol=1e-12,rtol=0)
        y = (target-p).ravel()
        gram += design.T@design
        rhs += design.T@y
        scale += y@y
    mat = gram+ridge*np.diag(np.diag(gram))
    coef = np.linalg.solve(mat,rhs)
    err = (coef@gram@coef-2*coef@rhs+scale)/scale
    return dict(coef=coef.tolist(),n_train=n_train,compact=compact,advect=advect,ridge=ridge,
                fit_relative_rmse=float(np.sqrt(err)),cond=float(np.linalg.cond(mat)))


def pilot():
    WORK.mkdir(exist_ok=True)
    models = {}
    for name,kwargs in (("tangent",{}),("small",dict(compact=True)),("no_advection",dict(advect=False))):
        t0 = time.perf_counter()
        models[name] = fit(**kwargs)
        print("fit",name,models[name]["fit_relative_rmse"],round(time.perf_counter()-t0,2))
    write(WORK/"models.json",dict(code=sha(Path(__file__)),models=models))
    scores = []
    for c in read(OUT/"protocol.json")["cases"]:
        if c["rep"] or not (OUT/"plus"/(c["key"]+".json")).is_file():
            continue
        with np.load(OUT/"plus"/(c["key"]+".npz")) as f:
            x,fine = f["initial"],f["ref32"].astype(float)
        noise = brownian(c)
        # identical, fixed subsample to limit exploratory work
        x,fine = x[:12000],fine[:12000]
        for name,model in models.items():
            p,d = response(x,c["sigma"],c["mu"],[z[:len(x)] for z in noise],
                           np.array(model["coef"]),model["compact"],model["advect"])
            for key,output in (("free",p),(name,p+d)):
                if key=="free" and name!="tangent":
                    continue
                r = output-fine
                ax = np.sort(output[:,0])-np.sort(fine[:,0])
                scores.append(dict(key=c["key"],model=key,dx=r[:,0].mean(),
                                   strong=np.sqrt(np.mean(np.sum(r*r,axis=1))),xw=np.sqrt(np.mean(ax**2))))
        print(c["key"],[(r["model"],round(r["strong"],5),round(r["xw"],5)) for r in scores[-4:]])
    write(WORK/"scores.json",scores)


if __name__=="__main__":
    pilot()
