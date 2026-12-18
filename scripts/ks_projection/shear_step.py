"""Brownian-bridge shear quadrature and controls for the temporal error study.

Over [0,h] write Z=Delta W/sqrt(h), A=sqrt(12) integral_0^1
(W(th)/sqrt(h) - t Z) dt. Z and A are independent standard normal vectors.
Given (Z,A), W(th)/sqrt(h) has mean t Z + sqrt(3) t(1-t) A and marginal
variance t(1-t)[1-3t(1-t)]. Given Z alone the second mean term is absent,
variance t(1-t). For two transverse dimensions and Gaussian shear use
E exp(-|a+sqrt(v)G|^2) = exp(-|a|^2/(1+2v))/(1+2v), G standard normal.
This is a conditional expectation of the shear integral for *frozen*
transverse drift. Its quadrature is a numerical approximation and does not
generate the missing conditional fluctuation. With interacting drift,
evaluate it at an approximate shifted midpoint. No order claim for KS.

Shifted Euler and additive-noise SRA1 formulas follow the comparisons in
Foster, dos Reis & Strange, SIAM J Sci Comput, DOI 10.1137/23M155147X,
eq. (5.8) and the equation after (5.9). Their H = sqrt(h/12) A.
"""
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
import torch
from .physics import OUT,sha,write,export,shear,double,launch,log,full_force,batch_force
from .controls import generator
from .fast import project_fast
from .anchors import cartesian
from .mesh import Mesh


def drivers(z,a,k):
    # Orthogonal decomposition of a continuous Brownian path on a fine grid.
    assert z.shape==a.shape and len(z)%k==0
    if k==len(z):
        return z,a
    q = len(z)//k
    u = z.reshape(k,q,-1,3)
    v = a.reshape(k,q,-1,3)
    w = np.sqrt(12.)*(.5-(np.arange(q)+.5)/q)
    np.testing.assert_allclose([np.mean(w),np.mean(w*w)+q**-2],[0.,1.],atol=3e-14,rtol=0)
    return u.sum(1)/np.sqrt(q),(np.einsum("kqnd,q->knd",u,w)+v.sum(1)/q)/np.sqrt(q)


@lru_cache(None)
def nodes(order):
    t,w = np.polynomial.legendre.leggauss(order)
    return tuple((float((b+1)*.5),float(q*.5)) for b,q in zip(t,w))


def average_np(x,y,a,muh,order=6):
    result = np.zeros(len(x))
    for t,w in nodes(order):
        s = t*(1.-t)
        u = x[:,1:]+t*(y[:,1:]-x[:,1:])
        if a is not None:
            u += math.sqrt(6*muh)*s*a[:,1:]
            s *= 1.-3.*s
        v = 1.+4*muh*s
        result += (w/v)*np.exp(-(u*u).sum(1)/v)
    return result


@lru_cache(None)
def source(order,area):
    lines = []
    for t,w in nodes(order):
        s = t*(1-t)
        alpha = math.sqrt(6.)*s if area else 0.
        cov = 4.*s*(1.-3.*s if area else 1.)
        lines.append(f"""
    {{
        double dy=y+{t:.17g}*ey+{alpha:.17g}*ay;
        double dz=z+{t:.17g}*ez+{alpha:.17g}*az;
        double v=1.+{cov:.17g}*muh;
        r+=({w:.17g}/v)*exp(-(dy*dy+dz*dz)/v);
    }}
""")
    return r"""
extern "C" __global__ void integrate_shear(const double* x, double* out, const double* a,
                                  double muh,double shear,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double y=x[3*i+1], z=x[3*i+2],ey=out[3*i+1]-y,ez=out[3*i+2]-z;
    double ay=sqrt(muh)*a[3*i+1],az=sqrt(muh)*a[3*i+2],r=0.;
"""+"\n".join(lines)+"""
    out[3*i]+=shear*r;
}
"""


def conditional_step(x,out,a,muh,strength,order=6):
    assert x.shape==out.shape and x.is_contiguous() and out.is_contiguous() and x.data_ptr()!=out.data_ptr()
    assert x.dtype==out.dtype==torch.float64 and x.is_cuda and x.device==out.device
    if a is not None:
        assert a.is_contiguous() and a.device==x.device and a.dtype==x.dtype and a.shape==x.shape
    launch(source(order,a is not None),"integrate_shear",(len(x)+127)//128,128,
           x,out,x if a is None else a,float(muh),float(strength),len(x))
    return out


class Force:
    def __init__(self,c,name):
        self.c,self.name,self.count = c,name,0
        self.rng = generator(c["rbm"])
        self.mesh = Mesh(int(name[5:]),c,4) if name.startswith("cubic") else None

    def __call__(self,p):
        self.count += 1
        c,name = self.c,self.name
        if self.mesh is not None:
            return self.mesh(p)
        if name=="free":
            return torch.zeros_like(p)
        if name=="exact":
            return full_force(p,c["delta"],c["kernel"])
        perm = torch.randperm(len(p),device=p.device,generator=self.rng)
        if name.startswith("rbm"):
            m,d = int(name[3:]),None
        elif name.startswith("p"):
            m,d = map(int,name[1:].split("d"))
        elif name.startswith("c"):
            d,m = map(int,name[1:].split("m"))
        else:
            raise ValueError(name)
        b = batch_force(p,perm,m,c["delta"],c["kernel"])
        if d is None:
            return b
        return project_fast(p,b,d) if name.startswith("p") else cartesian(p,b,d)


def needs_area(scheme):
    return scheme in ("shift","sra1","bridge","bridge_nolag","bridge_left")


def integrate(x,z,a,c,name,scheme,order=6):
    assert c["profile"]=="gaussian" and c["dim"]==3
    solver = Force(c,name)
    p = double(x).clone()
    w = double(z)
    use = needs_area(scheme)
    aux = double(a) if use else None
    assert (not use) or aux.shape==w.shape
    dt = c["T"]/len(z)
    sdt = c["sigma"]*dt
    muh = c["mu"]*dt
    std = math.sqrt(2*muh)
    hg = dt*c["g"]
    lagged = 0.
    def drift(q):
        y = hg*solver(q)
        shear_e = sdt*torch.exp(-q[:,1].square()-q[:,2].square())
        y[:,0] += shear_e
        return y
    for j,t in enumerate(w):
        eta = std*t
        A = aux[j] if use else None
        if scheme=="split":
            shear(p,sdt)
            p = p+hg*solver(p)+eta
        elif scheme=="half":
            shear(p,.5*sdt)
            p = p+hg*solver(p)+eta
            shear(p,.5*sdt)
        elif scheme=="em":
            p = p+drift(p)+eta
        elif scheme=="heun":
            b = drift(p)
            p = p+.5*(b+drift(p+b+eta))+eta
        elif scheme=="shift":
            p = p+drift(p+.5*eta+(std/math.sqrt(12))*A)+eta
        elif scheme=="sra1":
            b = drift(p)
            q = p+.75*(b+eta+(std/math.sqrt(3))*A)
            p = p+(1./3)*b+(2./3)*drift(q)+eta
        elif scheme in ("bridge0","bridge","bridge_nolag","bridge_left"):
            if scheme=="bridge_left":
                q = p.clone()
            else:
                q = p+.5*eta
                if use:
                    q += (std/math.sqrt(12))*A
                if scheme!="bridge_nolag":
                    q += .5*lagged
            shear(q,.5*sdt)
            lagged = hg*solver(q)
            out = p+lagged+eta
            p = conditional_step(p,out,A,muh,sdt,order)
        else:
            raise ValueError(scheme)
    y = p.cpu().numpy()
    assert np.isfinite(y).all()
    assert solver.count==len(z)*(2 if scheme in ("heun","sra1") else 1)
    return y,solver.count


def test():
    from .controls import compute
    from .physics import input_cloud
    rng = np.random.default_rng(72350001)
    torch.set_num_threads(1)
    x = rng.normal(size=(4096,3))
    z,a = (rng.normal(size=(64,4096,3)) for _ in range(2))
    rows = []
    for k in (1,4,16,32):
        Z,A = drivers(z,a,k)
        Z2,A2 = drivers(*drivers(z,a,32),k)
        np.testing.assert_allclose(Z,Z2,atol=2e-13,rtol=0)
        np.testing.assert_allclose(A,A2,atol=2e-13,rtol=0)
        for mu in [.35,4.,16.]:
            muh = mu*.02/k
            v = x+np.sqrt(2*muh)*Z[0]
            for area in (False,True):
                h = A[0] if area else None
                ref = average_np(x,v,h,muh,48)
                for order in (3,6,10):
                    pred = average_np(x,v,h,muh,order)
                    gpu = conditional_step(double(x),double(v),double(h) if area else None,
                                           muh,1.,order).cpu().numpy()
                    err = abs(pred-ref)
                    impl = abs(gpu[:,0]-v[:,0]-pred)
                    assert impl.max()<3e-13
                    assert np.array_equal(gpu[:,1:],v[:,1:])
                    rows.append(dict(k=k,mu=mu,area=area,order=order,max_error=err.max(),
                                rms=np.sqrt(np.mean(err**2)),implementation=impl.max()))
    c = dict(n=4096,initial=9010101,noise=9010102,rbm=9010103,steps=16,
             dim=3,delta=.1,kernel="ks",initial_law="ball",profile="gaussian",T=.02,
             sigma=208.,mu=3.6,g=-1)
    x,w = input_cloud(c)
    compare = []
    for name in ["free","rbm8","p8d8"]:
        y,_ = integrate(x,w,None,c,name,"split")
        truth = compute(x,w,c,name)
        err = float(abs(y-truth).max())
        assert err<1e-12
        compare.append(dict(name=name,error=err))
    for scheme in ("bridge","bridge0","bridge_nolag","bridge_left"):
        q = x.copy()
        y,_ = integrate(x,w,a[:16],c,"free",scheme)
        for j,t in enumerate(w):
            out = q+np.sqrt(2*c["mu"]*c["T"]/len(w))*t
            out[:,0] += (c["sigma"]*c["T"]/len(w))*average_np(q,out,a[j] if needs_area(scheme)
                                else None,c["mu"]*c["T"]/len(w),6)
            q = out
        err = float(abs(y-q).max())
        assert err<1e-12
        compare.append(dict(name=scheme,error=err))
    write(OUT/"shear_checks.json",dict(code=sha(Path(__file__)),rows=rows,replay=compare))
    log("BRIDGE STEPS CHECKED",len(rows),max(r["implementation"] for r in rows),
        max(r["rms"] for r in rows if r["order"]==6 and r["k"]>=4))


if __name__=="__main__":
    test()
