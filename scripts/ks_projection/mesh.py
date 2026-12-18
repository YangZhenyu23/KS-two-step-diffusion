"""Particle-mesh comparison with an isolated (doubled-grid) FFT convolution.

Linear or cubic interpolation, the same weights in both directions. Normalized
mass is deposited on nodes. The grid encloses the cloud at every time step.
"""
from pathlib import Path
from functools import lru_cache
import math,time,sys
import torch
import numpy as np
from .physics import ROOT,OUT,ORIGINAL,read,write,sha,log,export,launch,shear,double,pair_numpy

@lru_cache(None)
def assignment(code,order):
    assert code in ("deposit","interpolate") and order in (2,4)
    s = r"""
#define ORDER OOO
__device__ __forceinline__ int weights(double x,double* w) {
    int i=(int)floor(x);
    double t=x-i;
    #if ORDER == 2
    w[0]=1.-t;
    w[1]=t;
    return i;
    #else
    w[0]=-t*(1.-t)*(2.-t)/6.;
    w[1]=(1.+t)*(1.-t)*(2.-t)*.5;
    w[2]=(1.+t)*t*(2.-t)*.5;
    w[3]=-(1.+t)*t*(1.-t)/6.;
    return i-1;
    #endif
}
extern "C" __global__ void FFF(const double *x,const double *o,const double *ih,
                               double *mesh,double *f,int n,int m) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    double a[ORDER],b[ORDER],c[ORDER];
    int L=2*m;
    int r=weights((x[3*j]-o[0])*ih[0],a);
    int s=weights((x[3*j+1]-o[1])*ih[1],b);
    int t=weights((x[3*j+2]-o[2])*ih[2],c);
    if(r<0 || s<0 || t<0 || r+ORDER>m || s+ORDER>m || t+ORDER>m){
        f[3*j]=1.e300;
        return;
    }
    double X=0.,Y=0.,Z=0.;
    #pragma unroll
    for(int i=0;i<ORDER;i++){
      #pragma unroll
      for(int l=0;l<ORDER;l++){
        #pragma unroll
        for(int k=0;k<ORDER;k++){
          int pos=((r+i)*L+s+l)*L+t+k;
          double w=a[i]*b[l]*c[k];
          AAA
        }
      }
    }
    BBB
}
"""
    if code=="deposit":
        s = s.replace("AAA","atomicAdd(mesh+pos,w/n);").replace("BBB","")
    else:
        s = s.replace("AAA","X+=w*mesh[pos];Y+=w*mesh[pos+L*L*L];Z+=w*mesh[pos+2*L*L*L];")
        s = s.replace("BBB","f[3*j]=X; f[3*j+1]=Y; f[3*j+2]=Z;")
    return s.replace("FFF",code).replace("OOO",str(order))


def spectrum(m,h,delta,kind):
    u = torch.arange(2*m,dtype=h.dtype,device=h.device)
    u = torch.where(u<m,u,u-2*m)
    u[m] = 0.
    coords = [a*b for a,b in zip(torch.meshgrid(u,u,u,indexing="ij"),h)]
    d = sum(a.square() for a in coords)
    v = d+delta**2
    if kind=="ks":
        factor = 4*(d-delta**2)/(torch.sqrt(d.clamp_min(1e-30))*v.square())
    elif kind=="plummer":
        factor = 4/(v*torch.sqrt(v))
    elif kind=="log":
        factor = 4/v
    else:
        raise ValueError(kind)
    # A shift of m along an axis never enters an interaction of two occupied nodes.
    factor[m,:,:]=0.
    factor[:,m,:]=0.
    factor[:,:,m]=0.
    k = torch.stack([factor*a for a in coords])
    return torch.fft.rfftn(k,dim=(-3,-2,-1))


class Mesh:
    def __init__(self,m,c,order=2):
        self.m,self.c,self.order = int(m),c,int(order)
        assert 8<=m<=192 and c["dim"]==3
        self.h = None
        self.kernel = None
        self.rebuilds = 0

    def __call__(self,x):
        assert x.is_cuda and x.dtype==torch.float64 and x.is_contiguous()
        lo,hi = torch.aminmax(x,dim=0)
        n,m,c,order = len(x),self.m,self.c,self.order
        # Centering at a translated domain is harmless. Increase mesh spacing
        # only if the support would exceed the available grid.
        pad = (order-2)//2+.01
        required = (hi-lo)/(m-1-2*pad)
        if self.h is None:
            # Envelope uses only the known diffusion scale, shear and current support.
            typical = 2.4+9*math.sqrt(2*c["mu"]*c["T"])
            adv = abs(c["sigma"]*c["T"])*(2 if c["profile"]=="tilted" else 1)
            nominal = torch.tensor([typical+adv,typical,typical],device=x.device,dtype=x.dtype)
            self.h = torch.maximum(nominal/(m-1-2*pad),required*1.01)
        elif (required>self.h).any().item():
            self.h = torch.maximum(required*1.05,self.h)
            self.kernel = None
        if self.kernel is None:
            self.kernel = spectrum(m,self.h,c["delta"],c["kernel"])
            self.rebuilds += 1
        origin = ((lo+hi)-(m-1)*self.h)*.5
        ih = self.h.reciprocal()
        rho = torch.zeros((2*m,2*m,2*m),device=x.device,dtype=x.dtype)
        f = torch.empty_like(x)
        launch(assignment("deposit",order),"deposit",(n+127)//128,128,x,origin,ih,rho,f,n,m)
        force = torch.fft.irfftn(self.kernel*torch.fft.rfftn(rho),s=rho.shape,dim=(-3,-2,-1)).contiguous()
        launch(assignment("interpolate",order),"interpolate",(n+127)//128,128,x,origin,ih,force,f,n,m)
        return f


def integrate(x,z,c,m,order):
    p = double(x).clone()
    z = double(z)
    dt = c["T"]/len(z)
    q = math.sqrt(2*c["mu"]*dt)
    solver = Mesh(m,c,order)
    for w in z:
        shear(p,c["sigma"]*dt,c["profile"])
        f = solver(p)
        p = p+dt*c["g"]*f+q*w
    y = p.cpu().numpy()
    assert np.isfinite(y).all() and abs(y).max()<1.e5
    return y,solver.rebuilds


def cpu_stencil(p,h,m,c,order):
    lo,hi = p.min(0),p.max(0)
    origin = .5*((lo+hi)-(m-1)*h)
    u = (p-origin)/h
    base = np.floor(u).astype(int)-((order-2)//2)
    t = u-base
    offsets = np.array(list(__import__("itertools").product(range(order),repeat=3)))
    nodes = (base[:,None,:]+offsets[None,:,:])*h
    weights = np.ones((len(p),len(offsets)))
    for axis in range(3):
        a = offsets[:,axis]
        for j in range(order):
            weights *= np.where(a==j,1.,(t[:,axis,None]-j)/np.where(a==j,1,a-j))
    np.testing.assert_allclose(weights.sum(1),1,atol=1e-13)
    X = nodes.reshape(-1,3)
    K = pair_numpy(X[:,None,:]-X[None,:,:],c["delta"],c["kernel"])
    on_grid = np.einsum("ijk,j->ik",K,weights.ravel())/len(p)
    return np.einsum("ijk,ij->ik",on_grid.reshape(len(p),-1,3),weights)


def verify():
    rng = np.random.default_rng(559142)
    x = rng.normal(size=(11,3))
    x[1] = x[0]
    x[3,0] = 8.
    checks = []
    for order in (2,4):
        for m in (16,32):
            for kind in ("ks","plummer"):
                c = dict(dim=3,kernel=kind,profile="gaussian",T=.02,sigma=66.,mu=1.2,delta=.1)
                solver = Mesh(m,c,order)
                f = solver(double(x)).cpu().numpy()
                other = cpu_stencil(x,solver.h.cpu().numpy(),m,c,order)
                diff = float(abs(f-other).max())
                avg = float(abs(f.mean(0)).max())
                assert max(diff,avg)<1e-9,(diff,avg)
                checks.append(dict(order=order,m=m,kind=kind,diff=diff,avg=avg))
    write(OUT/"mesh_check.json",dict(script=sha(Path(__file__)),checks=checks))
    log("MESH CHECK",len(checks),max(r["diff"] for r in checks))


def pilot():
    from .pilot import make
    spec = read(ORIGINAL/"protocol.json")
    rows = []
    for cell in (0,7,4,3,5,6,1,2):
        c = next(v for v in spec["cases"] if v["cell"]==cell and v["rep"]==0 and v["h"]==1)
        for g in (1,-1):
            x,z,par,ref = make(c,spec,g)
            par.update(T=.02,dim=3,profile="gaussian",delta=.1,kernel="ks")
            for m,order in [(16,2),(16,4),(24,4),(32,2),(32,4),(48,4),(64,2),(64,4)]:
                start = time.perf_counter()
                y,count = integrate(x,z,par,m,order)
                runtime = time.perf_counter()-start
                e = y-ref
                rows.append(dict(m=m,order=order,cell=cell,g=g,rebuilds=count,sec=runtime,
                       path=np.sqrt(np.mean(np.sum(e**2,axis=1))),
                       xw=np.sqrt(np.mean((np.sort(y[:,0])-np.sort(ref[:,0]))**2))))
            export(OUT/"mesh_pilot.csv",rows)
            log("pilot",cell,g,[round(float(r["path"]),6) for r in rows[-8:]])
    log("MESH PILOT DONE")


if __name__=="__main__":
    torch.set_num_threads(1)
    verify()
    if "pilot" in sys.argv:
        pilot()
