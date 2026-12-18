"""Independent row queries for prospective diagnostics. No reference trajectories needed."""
from functools import lru_cache
from pathlib import Path
import math
import time
import numpy as np
import torch
from .physics import (PAIR_SOURCE,KERNELS,OUT,write,sha,launch,log,double,batch_force,full_force,
                      pair_numpy,input_cloud,shear)
from .controls import generator
from .fast import project_fast

# 128 threads per chunk, up to 64 chunks per target. The queried row indices are fixed
# before the update permutation and independent of the batch force used for the update.
SELECT_SOURCE = PAIR_SOURCE.split('extern "C"')[0]+r"""
extern "C" __global__ void selected(const double* p,const long long* indices,double* sums,
                            int n,int ns,int chunks,double a,int kind) {
    int k=blockIdx.x/chunks, blk=blockIdx.x%chunks;
    int i=(int)indices[k],tid=threadIdx.x;
    double x=p[3*i],y=p[3*i+1],z=p[3*i+2],s=0.,t=0.,v=0.;
    for(int j=tid+blk*128;j<n;j+=128*chunks){
        double X=x-p[3*j],Y=y-p[3*j+1],Z=z-p[3*j+2];
        double w=kernel_factor(X*X+Y*Y+Z*Z,a,kind);
        s+=X*w;t+=Y*w;v+=Z*w;
    }
    __shared__ double part[3][4];
    for(int l=16;l;l/=2){
        s+=__shfl_down_sync(0xffffffff,s,l);
        t+=__shfl_down_sync(0xffffffff,t,l);
        v+=__shfl_down_sync(0xffffffff,v,l);
    }
    if((tid&31)==0){part[0][tid/32]=s;part[1][tid/32]=t;part[2][tid/32]=v;}
    __syncthreads();
    if(tid<3) sums[3*blockIdx.x+tid]=((part[tid][0]+part[tid][1])+(part[tid][2]+part[tid][3]))/n;
}
"""


def selected(p,ix,delta=.1,kernel="ks"):
    assert p.shape==(len(p),3) and p.is_contiguous() and p.dtype==torch.float64 and p.is_cuda
    assert ix.is_contiguous() and ix.dtype==torch.int64 and ix.ndim==1 and ix.device==p.device
    n,l = len(p),len(ix)
    chunks = min(64,(n+127)//128,max(1,(4096+l-1)//l))
    sums = torch.empty((l,chunks,3),device=p.device,dtype=p.dtype)
    launch(SELECT_SOURCE,"selected",chunks*l,128,p,ix,sums,n,l,chunks,float(delta**2),KERNELS[kernel])
    return sums.sum(1)


@lru_cache(None)
def pieces(d):
    return [(i,j,t-i-j) for t in range(d+1) for i in range(t+1) for j in range(t-i+1)]


@lru_cache(None)
def pack_code(d):
    body = "\n".join(f"    out[{a}*n+i]=w*A[{i}]*B[{j}]*C[{k}];"
                      for a,(i,j,k) in enumerate(pieces(d)))
    return r"""
extern "C" __global__ void compact(const double* p,const double* mu,const double* W,
                                    double* out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double x=p[3*i]-mu[0],y=p[3*i+1]-mu[1],z=p[3*i+2]-mu[2];
    double a=x*W[0]+y*W[1]+z*W[2];
    double b=x*W[3]+y*W[4]+z*W[5];
    double c=x*W[6]+y*W[7]+z*W[8];
    double w=1./(1.+a*a+b*b+c*c),s=1.4142135623730951*sqrt(w);
    double A[DEG+1],B[DEG+1],C[DEG+1];
    A[0]=B[0]=C[0]=1.;A[1]=a*s;B[1]=b*s;C[1]=c*s;
    #pragma unroll
    for(int j=2;j<=DEG;j++) {
        A[j]=2*A[1]*A[j-1]-A[j-2];
        B[j]=2*B[1]*B[j-1]-B[j-2];
        C[j]=2*C[1]*C[j-1]-C[j-2];
    }
    BODY
}
""".replace("DEG",str(d)).replace("BODY",body)


def cartesian(p,b,d=5):
    n = len(p)
    assert 2<=d<=9 and p.shape==b.shape==(n,3) and n>len(pieces(d))
    mean = p.mean(0)
    q = p-mean
    gram = (q.T@q)*(5./n)
    L,info = torch.linalg.cholesky_ex(gram)
    W,info = torch.linalg.inv_ex(L)
    a = torch.empty((len(pieces(d)),n),dtype=p.dtype,device=p.device)
    launch(pack_code(d),"compact",(n+127)//128,128,p,mean,W.contiguous(),a,n)
    a = a-a.mean(1,keepdim=True)
    a = a*a.square().sum(1,keepdim=True).clamp_min(1e-28).rsqrt()
    gram = a@a.T
    rhs = a@b
    coeff,info = torch.linalg.solve_ex(gram,rhs)
    return a.T@coeff


def project(p,b,space):
    return (project_fast(p,b,degree=int(space[1:])) if space[0]=="a"
            else cartesian(p,b,d=int(space[1:])))


def test():
    torch.set_num_threads(1)
    rng = np.random.default_rng(80150199)
    rows = []
    for n in [213,2048,8192,65536,100000]:
        x = rng.normal(size=(n,3))
        x[:,0] += 6*(np.sin(2*x[:,1])*np.cos(x[:,2])+.6)
        x[1]=x[0]
        p = double(x)
        ix = np.r_[0,1,rng.choice(np.arange(2,n),size=29,replace=False)]
        ids = torch.as_tensor(ix,dtype=torch.long,device=p.device)
        for k in ["ks","plummer","log"]:
            a = selected(p,ids,.05,k).cpu().numpy()
            u = pair_numpy(x[ix,None]-x[None],.05,k).mean(1)
            err = float(abs(a-u).max())
            rows.append(dict(check="rows",n=n,kernel=k,max_error=err))
            assert err<5e-11
        if n in [2048,8192]:
            q = x-x.mean(0)
            s = q@np.linalg.inv(np.linalg.cholesky(q.T@q*(5./n))).T
            w = 1/(1+(s*s).sum(1))
            b = rng.normal(size=(n,3))
            for d in [3,5,7]:
                A,B,C = [np.polynomial.chebyshev.chebvander(t,d) for t in
                        (s*np.sqrt(2*w[:,None])).T]
                X = np.column_stack([w*A[:,i]*B[:,j]*C[:,l] for i,j,l in pieces(d)])
                X -= X.mean(0)
                coeff,_,rank,sv = np.linalg.lstsq(X,b,rcond=None)
                expected = X@coeff
                y = cartesian(p,double(b),d).cpu().numpy()
                rot = np.linalg.qr(rng.standard_normal((3,3)))[0]
                other = cartesian(double(x@rot+.3),double(b@rot),d).cpu().numpy()
                err = float(abs(y-expected).max())
                sym = float(abs(other-y@rot).max())
                assert rank==len(pieces(d)) and max(err,sym)<2e-7
                rows.append(dict(check="cart",n=n,d=d,rank=int(rank),max_error=err,
                            rotation=sym,condition=float(sv.max()/sv.min()),mean=float(abs(y.mean(0)).max())))
    write(OUT/"anchor_checks.json",dict(code=sha(Path(__file__)),rows=rows))
    log("CHECKS",len(rows),max(x["max_error"] for x in rows),max(x.get("rotation",0.) for x in rows))


if __name__=="__main__":
    test()
