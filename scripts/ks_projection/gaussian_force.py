"""Gaussian convolution of radial interactions in three dimensions.

For K(z)=psi(|z|) z/|z|, let ell be the standard deviation of a 3D
Gaussian. The smoothed vector at radius r has magnitude
  integral psi(ell*s) s^2 / sqrt(2*pi) ds
       * integral_{-1}^1 t exp[-(s^2+R^2)/2 + R s t] dt ,
where R=r/ell. Integrate angles analytically. Tabulate the magnitude divided by
r on a compactified grid. The inverse-square (delta=0) case has a separate
analytic formula used only for validation.
"""
from pathlib import Path
from functools import lru_cache
import math,time
import numpy as np
from scipy.special import roots_legendre,erf
import torch
from .physics import OUT,sha,read,write,log,double,PAIR_SOURCE,launch
from .mesh import Mesh,assignment


def magnitude(s,d,kind):
    q = s*s+d*d
    if kind=="ks":
        return 4*(s*s-d*d)/(q*q)
    if kind=="plummer":
        return 4*s/(q*np.sqrt(q))
    if kind=="coulomb":
        return 4/(s*s)
    raise ValueError(kind)


def angular(R,s):
    a = R*s
    # The exp-scaled expression is safe far from the origin.
    v = np.maximum(a,1.e-6)
    main = ((v-1)*np.exp(-.5*(R-s)**2)+(v+1)*np.exp(-.5*(R+s)**2))/(v*v)
    idx = a<.075
    a0 = a[idx]
    b = a0*a0
    # int t exp(a*t) dt = 2(a/3+a^3/30+a^5/840+a^7/45360+...)
    series = 2*a0*(1/3+b*(1/30+b*(1/840+b*(1/45360+b/3991680))))
    main[idx] = series*np.exp(-.5*(R*R+s*s)[idx])
    return main


def factor_np(r,ell,d,kind="ks",order=18):
    # Exactly integrate the radial component's polar angle; adapt the integration
    # origin to r, resolving both the near-origin layer and the Gaussian tails.
    assert ell>0 and np.min(r)>=0
    R = np.asarray(r,dtype=float).reshape(-1,1)/ell
    z,w = roots_legendre(order)
    edges = np.array([-11.,-7.,-4.,-2.,-1.,0.,1.,2.,4.,7.,11.])
    low = np.maximum(-R,edges[0])
    cuts = np.clip(edges[None,:],low,11.)
    if d>0 and d/ell<.6:
        extra = -R+np.array([.5,1.,2.,4.,8.,16.])*d/ell
        cuts = np.sort(np.column_stack([cuts,np.clip(extra,low,11.)]),axis=1)
    u = np.maximum(R,1.e-12)
    value = np.zeros(len(R))
    for i in range(cuts.shape[1]-1):
        left = cuts[:,i:i+1]
        h = .5*(cuts[:,i+1:i+2]-left)
        idx = np.nonzero(h.ravel()>0)[0]
        if not len(idx):
            continue
        s = np.maximum((R[idx]+left[idx])+h[idx]*(1+z),1e-40)
        ang = angular(R[idx],s)
        scale = ang/(ell*u[idx])
        zero = R[idx,0]==0.
        if zero.any():
            t = s[zero]
            scale[zero] = (2./3)*t*np.exp(-.5*t*t)/ell
        v = s*s*magnitude(s*ell,d,kind)*scale
        value[idx] += h[idx,0]*(v@w)/np.sqrt(2*np.pi)
    return value.reshape(np.shape(r))


@lru_cache(maxsize=64)
def table(ell,delta,kind,nodes=2048):
    # r=s*t/(1-t). Endpoint at infinity is exactly zero.
    scale = math.sqrt(ell*max(ell,delta))
    t = np.arange(nodes)/nodes
    f = factor_np(scale*t/(1-t),ell,delta,kind)
    values = np.r_[f,0.]
    assert np.isfinite(values).all()
    return scale,values


def interpolate_np(r,scale,tab):
    m = len(tab)-1
    s = m*r/(r+scale)
    i = np.clip(s.astype(np.int64)-1,0,m-3)
    t = s-i
    return (tab[i]*((1-t)*(2-t)*(3-t)/6.)+tab[i+1]*(t*(2-t)*(3-t)/2.)+
            tab[i+2]*(t*(t-1)*(3-t)/2.)+tab[i+3]*(t*(t-1)*(t-2)/6.))


FILTER = r"""
__device__ __forceinline__ double factor(double d,const double* tab,int L,double scale) {
    double r=sqrt(d);
    double s=L*r/(r+scale);
    int i=min(L-3,max(0,int(s)-1));
    double t=s-i;
    return (tab[i]*((1.-t)*(2.-t)*(3.-t)/6.)+tab[i+1]*(t*(2.-t)*(3.-t)/2.)+
            tab[i+2]*(t*(t-1.)*(3.-t)/2.)+tab[i+3]*(t*(t-1.)*(t-2.)/6.));
}
extern "C" __global__ void lookup(const double* d,double* v,int n,const double* tab,int L,double scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) v[i]=factor(d[i],tab,L,scale);
}
"""
SAMPLES = PAIR_SOURCE[PAIR_SOURCE.index('extern "C"'):]
FILTER += SAMPLES.replace("double a,int kind","const double* tab,int L,double scale").replace(
            "kernel_factor(X*X+Y*Y+Z*Z,a,kind)","factor(X*X+Y*Y+Z*Z,tab,L,scale)")


class Lookup:
    def __init__(self,ell,d,kind,nodes=2048):
        scale,tab = table(ell,d,kind,nodes)
        self.args = double(tab),nodes,scale

    def grid(self,d):
        assert d.is_contiguous() and d.is_cuda and d.dtype==torch.float64
        v = torch.empty_like(d)
        n = d.numel()
        launch(FILTER,"lookup",(n+127)//128,128,d,v,n,*self.args)
        return v

    def force(self,p,perm=None,m=None):
        n = len(p)
        assert p.is_cuda and p.is_contiguous() and p.dtype==torch.float64 and p.shape==(n,3)
        y = torch.empty_like(p)
        if perm is None:
            q = p.T.contiguous()
            for j in range(0,n,1024):
                launch(FILTER,"full",min(1024,n-j),128,q,y,n,j,*self.args)
        else:
            assert m>=2 and n%m==0 and perm.is_contiguous() and perm.device==p.device
            assert perm.dtype==torch.int64 and perm.shape==(n,)
            launch(FILTER,"batch",(n+127)//128,128,p,y,perm,n,int(m),*self.args)
        return y


class HeatMesh(Mesh):
    """Same isolated mesh as the comparator. Only the pair kernel changes."""
    def __init__(self,m,c,lookup,order=4):
        super().__init__(m,c,order)
        self.lookup = lookup

    def build(self):
        h,m = self.h,self.m
        u = torch.arange(2*m,dtype=h.dtype,device=h.device)
        u = torch.where(u<m,u,u-2*m)
        u[m] = 0.
        coords = [a*b for a,b in zip(torch.meshgrid(u,u,u,indexing="ij"),h)]
        d = sum(a.square() for a in coords)
        factor = self.lookup.grid(d.contiguous())
        factor[m,:,:]=0.
        factor[:,m,:]=0.
        factor[:,:,m]=0.
        return torch.fft.rfftn(torch.stack([factor*a for a in coords]),dim=(-3,-2,-1))

    def __call__(self,x):
        assert x.is_cuda and x.dtype==torch.float64 and x.is_contiguous()
        lo,hi = torch.aminmax(x,dim=0)
        n,m,c,order = len(x),self.m,self.c,self.order
        pad = (order-2)//2+.01
        required = (hi-lo)/(m-1-2*pad)
        if self.h is None:
            typical = 2.4+9*math.sqrt(2*c["mu"]*c["T"])
            adv = abs(c["sigma"]*c["T"])*(2 if c["profile"]=="tilted" else 1)
            nominal = torch.tensor([typical+adv,typical,typical],device=x.device,dtype=x.dtype)
            self.h = torch.maximum(nominal/(m-1-2*pad),required*1.01)
        elif (required>self.h).any().item():
            self.h = torch.maximum(required*1.05,self.h)
            self.kernel = None
        if self.kernel is None:
            self.kernel = self.build()
            self.rebuilds += 1
        origin = ((lo+hi)-(m-1)*self.h)*.5
        ih = self.h.reciprocal()
        rho = torch.zeros((2*m,2*m,2*m),device=x.device,dtype=x.dtype)
        f = torch.empty_like(x)
        launch(assignment("deposit",order),"deposit",(n+127)//128,128,x,origin,ih,rho,f,n,m)
        force = torch.fft.irfftn(self.kernel*torch.fft.rfftn(rho),s=rho.shape,
                                 dim=(-3,-2,-1)).contiguous()
        launch(assignment("interpolate",order),"interpolate",(n+127)//128,128,x,origin,ih,force,f,n,m)
        return f


def checks():
    torch.set_num_threads(1)
    rows = []
    rng = np.random.default_rng(78452309)
    for ell in [.003,.012,.05,.12,.25]:
        r = np.r_[0.,np.geomspace(1.e-7,150,930)]
        a = np.geomspace(.02,40.,450)
        exact = 4*(erf(a/np.sqrt(2))-np.sqrt(2/np.pi)*a*np.exp(-a*a/2))/(a*ell)**2
        conv = factor_np(a*ell,ell,0.,"coulomb")*a*ell
        gaussian = abs(conv-exact).max()/np.max(abs(exact))
        assert gaussian<1.e-10
        for k,d in [("ks",.1),("ks",.025),("plummer",.2)]:
            t = time.perf_counter()
            scale,tab = table(ell,d,k)
            sec = time.perf_counter()-t
            ref = factor_np(r,ell,d,k,order=36)*r
            val = interpolate_np(r,scale,tab)*r
            lookup = Lookup(ell,d,k)
            gpu = lookup.grid(double(r*r)).cpu().numpy()*r
            err = np.max(abs(ref-val))
            check = np.max(abs(gpu-val))
            assert check<3.e-10
            x = rng.standard_normal((96,3))
            x[1]=x[0]
            y = double(x)
            diff = x[:,None]-x[None,:]
            truth = (interpolate_np(np.linalg.norm(diff,axis=2),scale,tab)[...,None]*diff).mean(1)
            full = lookup.force(y).cpu().numpy()
            perm = torch.randperm(len(x),device=y.device)
            batch = lookup.force(y,perm,len(x)).cpu().numpy()
            test = max(abs(truth-full).max(),abs(truth-batch).max())
            assert test<2.e-10
            rows.append(dict(ell=ell,delta=d,kernel=k,coulomb_scaled_error=gaussian,
                       max_error=err,relative_peak=err/np.max(abs(ref)),seconds=sec,
                       lookup_check=check,force_check=test))
    write(OUT/"gaussian_checks.json",dict(script=sha(Path(__file__)),rows=rows))
    log("GAUSSIAN FILTER",len(rows),max(z["relative_peak"] for z in rows),
        max(z["max_error"] for z in rows),max(z["force_check"] for z in rows))


if __name__=="__main__":
    checks()
