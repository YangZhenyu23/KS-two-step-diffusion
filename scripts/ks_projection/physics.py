"""Kernels and independent direct drift checks. Unit signed force is scaled by g=chi/(16*pi)."""
from pathlib import Path
from functools import lru_cache
import ctypes as C
import time
import json
import csv
import os
import hashlib
import math
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results"/"fullscale"/"force_projection"
ORIGINAL = OUT.parent/"response_validation_v1"
OUT.mkdir(parents=True,exist_ok=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for x in iter(lambda:f.read(1048576),b""):
            h.update(x)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,data):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,allow_nan=False,indent=2),encoding="utf-8")
    temp.replace(path)


def export(path,rows):
    temp = path.with_suffix(path.suffix+".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)
    return sha(path)


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"),*args,flush=True)


def check(ret):
    if ret:
        raise RuntimeError("CUDA driver/NVRTC status "+str(ret))


@lru_cache(None)
def compile_kernel(source,name):
    torch.cuda.init()
    lib = Path(torch.__file__).parent/"lib"
    nv = C.CDLL(str(next(f for f in lib.glob("nvrtc64_*.dll") if ".alt." not in f.name)))
    drv = C.WinDLL("nvcuda.dll")
    ptr,ref = C.c_void_p,C.byref
    prog,mod,kernel = ptr(),ptr(),ptr()
    check(nv.nvrtcCreateProgram(ref(prog),source.encode(),(name+".cu").encode(),0,None,None))
    major,minor = torch.cuda.get_device_capability()
    flags = (C.c_char_p*2)(f"--gpu-architecture=sm_{major}{minor}".encode(),b"--fmad=false")
    ret = nv.nvrtcCompileProgram(prog,2,flags)
    length = C.c_size_t()
    if ret:
        nv.nvrtcGetProgramLogSize(prog,ref(length))
        msg = C.create_string_buffer(length.value)
        nv.nvrtcGetProgramLog(prog,msg)
        raise RuntimeError(msg.value.decode())
    check(nv.nvrtcGetCUBINSize(prog,ref(length)))
    binary = C.create_string_buffer(length.value)
    check(nv.nvrtcGetCUBIN(prog,binary))
    check(nv.nvrtcDestroyProgram(ref(prog)))
    check(drv.cuModuleLoadData(ref(mod),binary))
    check(drv.cuModuleGetFunction(ref(kernel),mod,name.encode()))
    return drv,mod,kernel


def launch(source,fn,blocks,threads,*args):
    drv,mod,kernel = compile_kernel(source,fn)
    values = [C.c_void_p(a.data_ptr()) if torch.is_tensor(a) else
              C.c_int(a) if isinstance(a,int) else C.c_double(float(a)) for a in args]
    params = (C.c_void_p*len(values))(*[C.addressof(a) for a in values])
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    check(drv.cuLaunchKernel(kernel,int(blocks),1,1,int(threads),1,1,0,stream,params,None))


PAIR_SOURCE = r"""
__device__ __forceinline__ double kernel_factor(double d,double a,int kind) {
    double u=d+a;
    if (d<=0.) return 0.;
    if (kind==0) return 4.*(d-a)/(sqrt(d)*(u*u));
    if (kind==1) return 4./(sqrt(u)*u);
    if (kind==2) return 4./u;
    return 4.;
}
extern "C" __global__ void batch(const double* p, double* f, const long long* ix,
                                int n,int m,double a,int kind) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=n) return;
    int i=(int)ix[k];
    double x=p[3*i],y=p[3*i+1],z=p[3*i+2],s=0.,t=0.,v=0.;
    int base=(k/m)*m;
    for(int j=base;j<base+m;j++){
        int r=(int)ix[j];
        double X=x-p[3*r],Y=y-p[3*r+1],Z=z-p[3*r+2];
        double w=kernel_factor(X*X+Y*Y+Z*Z,a,kind);
        s+=X*w;t+=Y*w;v+=Z*w;
    }
    double c=((double)(n-1))/((double)n*(m-1));
    f[3*i]=s*c; f[3*i+1]=t*c; f[3*i+2]=v*c;
}
extern "C" __global__ void full(const double* p, double* f, int n,int offset,
                               double a,int kind) {
    int i=blockIdx.x+offset;
    int tid=threadIdx.x;
    double x=p[i],y=p[i+n],z=p[i+n+n],s=0.,t=0.,v=0.;
    for(int j=tid;j<n;j+=128){
        double X=x-p[j],Y=y-p[j+n],Z=z-p[j+n+n];
        double w=kernel_factor(X*X+Y*Y+Z*Z,a,kind);
        s+=X*w; t+=Y*w; v+=Z*w;
    }
    __shared__ double part[3][4];
    for(int l=16;l;l/=2){
        s+=__shfl_down_sync(0xffffffff,s,l);
        t+=__shfl_down_sync(0xffffffff,t,l);
        v+=__shfl_down_sync(0xffffffff,v,l);
    }
    if ((tid&31)==0){part[0][tid/32]=s;part[1][tid/32]=t;part[2][tid/32]=v;}
    __syncthreads();
    if (tid<3) f[3*i+tid]=((part[tid][0]+part[tid][1])+(part[tid][2]+part[tid][3]))/n;
}
"""
KERNELS = {"ks":0,"plummer":1,"log":2,"linear":3}


def batch_force(p,perm,m,delta=.1,kernel="ks"):
    assert p.is_cuda and p.is_contiguous() and p.shape==(len(p),3) and p.dtype==torch.float64
    assert perm.dtype==torch.int64 and perm.is_contiguous() and perm.device==p.device
    n = len(p)
    assert n==len(perm) and n%m==0 and m>=2 and perm.ndim==1
    out = torch.empty_like(p)
    launch(PAIR_SOURCE,"batch",(n+127)//128,128,p,out,perm,n,int(m),float(delta**2),KERNELS[kernel])
    return out


def full_force(p,delta=.1,kernel="ks"):
    assert p.is_cuda and p.dtype==torch.float64 and p.shape==(len(p),3)
    n = len(p)
    out = torch.empty((n,3),dtype=p.dtype,device=p.device)
    pt = p.T.contiguous()
    for start in range(0,n,2048):
        launch(PAIR_SOURCE,"full",min(n-start,2048),128,pt,out,n,start,float(delta**2),KERNELS[kernel])
    return out


def pair_numpy(diff,delta=.1,kernel="ks"):
    rr = np.sum(diff*diff,axis=-1)
    u = rr+delta*delta
    if kernel=="ks":
        a = 4*(rr-delta**2)/(np.sqrt(np.maximum(rr,1e-300))*u*u)
    elif kernel=="plummer":
        a = 4/(np.sqrt(u)*u)
    elif kernel=="log":
        a = 4/u
    else:
        assert kernel=="linear"
        a = np.ones_like(rr)*4.
    return a[...,None]*diff


def input_cloud(c):
    n = int(c["n"])
    rng = np.random.default_rng(c["initial"])
    x = rng.standard_normal((n,3))
    if c.get("initial_law","ball")=="ball":
        x *= rng.random((n,1))**(1/3)/np.linalg.norm(x,axis=1,keepdims=True)
    elif c["initial_law"]=="gauss":
        x *= math.sqrt(.2)
    elif c["initial_law"]=="lobes":
        x *= .28
        x[:,1] += .58*rng.choice([-1.,1.],size=n)
    else:
        raise ValueError(c["initial_law"])
    z = np.random.default_rng(c["noise"]).standard_normal((c["steps"],n,3))
    return x,z


def shear(p,strength,profile="gaussian"):
    if profile=="gaussian":
        p[:,0] += strength*torch.exp(-p[:,1].square()-p[:,2].square())
    elif profile=="lorentz":
        p[:,0] += strength/(1+p[:,1].square()+p[:,2].square())
    elif profile=="gaussian2":
        p[:,0] += strength*torch.exp(-2*(p[:,1].square()+p[:,2].square()))
    elif profile=="tilted":
        p[:,0] += strength*torch.sin(2*p[:,1])*torch.cos(p[:,2])
    elif profile=="abc":
        x,y,z = p[:,0].clone(),p[:,1].clone(),p[:,2].clone()
        p[:,0] += strength*(torch.sin(z)+.5*torch.cos(y))
        p[:,1] += strength*(.7*torch.sin(x)+torch.cos(z))
        p[:,2] += strength*(.5*torch.sin(y)+.7*torch.cos(x))
    else:
        raise ValueError(profile)


def double(x):
    return torch.as_tensor(x,device="cuda",dtype=torch.float64).contiguous()


def verified():
    from scripts.ks_fp64_force import force
    rng = np.random.default_rng(765432)
    values = []
    for n in [128,512,2048]:
        x = rng.normal(size=(n,3))
        x[1] = x[0]
        p = double(x)
        ix = rng.permutation(n)
        perm = torch.as_tensor(ix,device="cuda")
        for kind,delta in [("ks",.1),("ks",.03),("plummer",.04),("log",.1),("linear",.1)]:
            f = full_force(p,delta,kind)
            for m in (4,32,n):
                y = batch_force(p,perm,m,delta,kind).cpu().numpy()
                good = y[ix].reshape(-1,m,3)
                q = x[ix].reshape(-1,m,3)
                diff = q[:2,:,None,:]-q[:2,None,:,:]
                check = pair_numpy(diff,delta,kind).sum(axis=2)*((n-1)/(n*(m-1)))
                error = float(np.max(abs(good[:2]-check)))
                zero = float(abs(good.mean(axis=1)).max())
                values.append(dict(n=n,m=m,kernel=kind,delta=delta,max_delta=error,imbalance=zero))
                assert max(error,zero)<1e-9
                if m==n:
                    np.testing.assert_allclose(f.cpu().numpy(),y,atol=1e-10,rtol=1e-11)
            if kind=="ks":
                torch.testing.assert_close(f,force(p,16*math.pi,delta),atol=1e-10,rtol=1e-11)
    log("verified",len(values),max(r["max_delta"] for r in values),max(r["imbalance"] for r in values))
    write(OUT/"kernel_checks.json",dict(script=sha(Path(__file__)),checks=values))


if __name__=="__main__":
    verified()
