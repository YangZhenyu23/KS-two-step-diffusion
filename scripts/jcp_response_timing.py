"""Same-noise GPU timings, with independent torch implementation of the tangent model."""
from pathlib import Path
import sys,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_response_blind import FOLDER, PROTOCOL, T, rbm, read, write, sha, response
from scripts.ks_fp64_force import simulate


@torch.no_grad()
def tangent_torch(x,s,m,noise,g,coef):
    # Evaluate the same parity-restricted dictionary by grouping monomials.
    # Each term in the training design is still present.
    p = torch.as_tensor(x,dtype=torch.float64,device="cuda").clone()
    z = torch.as_tensor(noise,dtype=p.dtype,device=p.device)
    dt = T/len(z)
    d = torch.zeros_like(p)
    ax,extra,tr = (coef[:20],coef[20:32],coef[32:])
    assert len(tr)==20
    for i,q in enumerate(z):
        a = dt*s*torch.exp(-p[:,1].square()-p[:,2].square())
        d[:,0] -= 2*a*(p[:,1]*d[:,1]+p[:,2]*d[:,2])
        p[:,0] += a
        scale2 = 1+10*m*dt*i
        root = float(np.sqrt(scale2))
        b = 1-1/scale2
        h = s*(i+1)*dt
        h = float(h/np.sqrt(scale2+h*h))
        u0 = (p[:,0]-p[:,0].mean())/root
        v0 = (p[:,1].square()+p[:,2].square())/scale2
        r = (1+u0.square()+v0).reciprocal()
        v = v0*r
        sr = torch.sqrt(r)
        u = u0*sr
        w = r*sr/scale2
        def f(k):
            c0 = k[0]+k[3]*b+k[5]*h*h+k[10]*b*b+k[16]*h*h*b+k[19]*h**4
            c1 = k[1]+k[4]*b+k[11]*b*b+k[15]*h*h
            c2 = k[2]+k[9]*b
            return (c0+r*(c1+r*(c2+k[8]*r))+v*(h*h*(k[7]+k[17]*b))+
                    h*u*((k[6]+b*k[14]+k[18]*h*h)+k[12]*r+k[13]*v))
        k = extra
        e0 = k[0]+k[3]*b+k[7]*h*h+k[11]*b*b
        extra_ax = h*(e0+r*((k[1]+b*k[8])+k[4]*r)+
                      v*((k[2]+b*k[9]+h*h*k[10])+k[5]*v+k[6]*r))
        ft = w*f(tr)/root
        force = torch.stack((w*(f(ax)*u0+extra_ax),ft*p[:,1],ft*p[:,2]),dim=1)
        d += dt*(force-force.mean(0))
        p += float(np.sqrt(2*m*dt))*q
    return (p+g*d).cpu().numpy()


@torch.no_grad()
def free_gpu(x,s,m,noise):
    p = torch.as_tensor(x,dtype=torch.float64,device="cuda").clone()
    z = torch.as_tensor(noise,dtype=p.dtype,device=p.device)
    dt = T/len(z)
    for w in z:
        p[:,0] += s*dt*torch.exp(-p[:,1].square()-p[:,2].square())
        p += float(np.sqrt(2*m*dt))*w
    return p.cpu().numpy()


def compare():
    torch.set_num_threads(1)
    rng = np.random.default_rng(363730)
    coeff = read(PROTOCOL)["models"]["tangent"]["coef"]
    rows = []
    for n in [32768,100000]:
        x = rng.normal(size=(n,3))
        x *= rng.random((n,1))**(1/3)/np.linalg.norm(x,axis=1,keepdims=True)
        x = x.astype(np.float32)
        z = rng.normal(size=(32,n,3))
        s,m = 207.,8.9
        p,d = response(x,s,m,z,np.array(coeff))
        diff = 0.
        for g in [1.,-1.]:
            gpu = tangent_torch(x,s,m,z,g,coeff)
            diff = max(diff,float(abs(p+g*d-gpu).max()))
        print("GPU-CPU max diff",n,diff)
        assert diff<1e-10
        np.testing.assert_allclose(free_gpu(x,s,m,z),p,atol=1e-10,rtol=0)
        times = {k:[] for k in ("free","tangent","rbm32")}
        for i in range(13):
            for name in rng.permutation(list(times)):
                g = (-1.)**i
                torch.cuda.synchronize()
                start = time.perf_counter()
                if name=="free":
                    y = free_gpu(x,s,m,z)
                elif name=="tangent":
                    y = tangent_torch(x,s,m,z,g,coeff)
                else:
                    y = rbm(x,s,m,z,g,64421+i)
                torch.cuda.synchronize()
                ms = 1e3*(time.perf_counter()-start)
                assert np.isfinite(y).all()
                if i>=3:
                    times[name].append(ms)
        # The reference kernel has run already, so NVRTC is warmed separately.
        simulate(x[:4096],s,m,z[:2,:4096])
        torch.cuda.synchronize()
        start = time.perf_counter()
        ref = simulate(x,s,m,z)
        torch.cuda.synchronize()
        elapsed = 1e3*(time.perf_counter()-start)
        row = dict(n=n,timings_ms=times,median_ms={k:np.median(t) for k,t in times.items()},
                   reference_ms=elapsed,max_cpu_diff=diff,
                   paired_error=np.sqrt(np.mean(np.sum((p+d-ref)**2,axis=1))))
        print(n,row["median_ms"],elapsed,row["paired_error"])
        rows.append(row)
    write(FOLDER/"timing.json",dict(protocol=sha(PROTOCOL),version=sha(Path(__file__)),rows=rows,
          torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
          protocol_notes="Pre-generated host initial cloud and Gaussian increments to host output, "
          "FP64 compute, 32 steps, includes transfers and batch permutations, excludes shared "
          "Brownian sampling, 3 warm runs plus 10 interleaved repeats, signs alternated. "
          "One separately timed all-pairs solve after warmup. sigma=207, mu=8.9."))


if __name__=="__main__":
    compare()
