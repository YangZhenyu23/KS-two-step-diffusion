"""Conservative axial projection using compact solid harmonics and one packed Gram solve.

Same centered space as i+2j<=d in axis_geometry. For order zero angular
modes the centered span of (1-h) polynomials of degree <= k equals the centered
span of all polynomials of degrees 1,...,k+1, eliminating a near-constant column.
"""
from functools import lru_cache
from pathlib import Path
import math
import time
import torch
import numpy as np
from .physics import launch, double, batch_force, full_force


def dimension(d):
    return sum(1+(d-i)//2 for i in range(d+1))


@lru_cache(None)
def kernel(d):
    size = dimension(d)
    assert 1<=d<=9 and size<=32
    source = r"""
#define DEG DDD
#define L LLL
#define M (L+3)
extern "C" __global__ void pack(const double *p, const double *f, const double *avg,
                              const double *avg2, double *a,int n,double scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double x=p[3*i],y=p[3*i+1],z=p[3*i+2];
    double sx=scale*sqrt(5.*fmax(avg2[0]-avg[0]*avg[0],1.e-20));
    double sr=scale*sqrt(2.5*fmax(avg2[1]+avg2[2],1.e-20));
    double X=(x-avg[0])/sx,R=sqrt(y*y+z*z),v=R/sr;
    double w=1./(1.+X*X+v*v);
    double u=X*sqrt(w),h=1.-w;
    double r=1.7*(1.+scale*scale)*h-1.;
    double ty=R>0.?y/R:0.,tz=R>0.?z/R:0.;
    double T[DEG/2+2];
    T[0]=1.;T[1]=r;
    #pragma unroll
    for(int l=2;l<DEG/2+2;l++)T[l]=2*r*T[l-1]-T[l-2];
    double H=1.,G=0.;
    int k=0;
    #pragma unroll
    for(int i0=0;i0<=DEG;i0++){
        #pragma unroll
        for(int j=0;j<=(DEG-i0)/2;j++){
            double mode=w*H*T[j];
            a[k*n+i]=(i0==0?T[j+1]:mode);
            a[(M+k)*n+i]=v*sqrt(w)*mode;
            k++;
        }
        double tmp=((2*i0+1)*u*H-i0*h*G)/(i0+1.);
        G=H;
        H=tmp;
    }
    a[L*n+i]=1.;a[(L+1)*n+i]=0.;a[(L+2)*n+i]=f[3*i];
    a[(M+L)*n+i]=ty;a[(M+L+1)*n+i]=tz;
    a[(M+L+2)*n+i]=ty*f[3*i+1]+tz*f[3*i+2];
}
extern "C" __global__ void solve(const double *gram,const double *mean_b,
                                double *coeff, int n,double reg) {
    int k=threadIdx.x;
    const double* g=gram+M*M*blockIdx.x;
    double* result=coeff+(L+3)*blockIdx.x;
    double a[L],rhs=0.,s=1.,m=0.,t=0.;
    int v=k<L?k:0;
    if(k<L){
        m=g[v*M+L]/n;
        t=g[v*M+L+1]/n;
        s=1./sqrt(fmax(g[v*M+v]/n-m*m-t*t,1.e-30));
        double y0=blockIdx.x==0?mean_b[0]:mean_b[1];
        double y1=blockIdx.x==0?0.:mean_b[2];
        rhs=s*(g[v*M+L+2]/n-m*y0-t*y1);
    }
    #pragma unroll
    for(int j=0;j<L;j++){
        double z=__shfl_sync(0xffffffff,s,j);
        a[j]=k<L?s*z*(g[v*M+j]/n-m*(g[j*M+L]/n)-t*(g[j*M+L+1]/n)):0.;
        if(k==j)a[j]+=reg;
    }
    // Gauss-Jordan on the diagonally equilibrated positive definite system.
    #pragma unroll
    for(int j=0;j<L;j++){
        double pivot=__shfl_sync(0xffffffff,a[j],j);
        double f=(k==j?0.:a[j]/pivot);
        double q=__shfl_sync(0xffffffff,rhs,j);
        rhs=(k==j?rhs/pivot:rhs-f*q);
        #pragma unroll
        for(int i=j+1;i<L;i++){
            double x=__shfl_sync(0xffffffff,a[i],j);
            a[i]=(k==j?a[i]/pivot:a[i]-f*x);
        }
    }
    double b=(k<L?rhs*s:0.);
    if(k<L)result[k]=b;
    double v0=m*b,v1=t*b;
    #pragma unroll
    for(int l=16;l>0;l/=2){
        v0+=__shfl_down_sync(0xffffffff,v0,l);
        v1+=__shfl_down_sync(0xffffffff,v1,l);
    }
    if(k==0){
        result[L]=v0;
        result[L+1]=v1;
        result[L+2]=0.;
    }
}
extern "C" __global__ void eval_field(const double* a,const double* b,double* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double x=0.,r=0.;
    #pragma unroll
    for(int j=0;j<L;j++){
        x+=a[j*n+i]*b[j];
        r+=a[(M+j)*n+i]*b[M+j];
    }
    out[3*i]=x-b[L];
    out[3*i+1]=r*a[(M+L)*n+i]-b[M+L];
    out[3*i+2]=r*a[(M+L+1)*n+i]-b[M+L+1];
}
"""
    return source.replace("DDD",str(d)).replace("LLL",str(size))


def pack(p,b,degree=8,factor=1.):
    n = len(p)
    assert b.shape==p.shape==(n,3) and b.is_contiguous() and p.is_contiguous()
    assert b.dtype==p.dtype==torch.float64 and b.is_cuda and p.is_cuda and p.device==b.device
    m = dimension(degree)+3
    a = torch.empty((2,m,n),dtype=p.dtype,device=p.device)
    launch(kernel(degree),"pack",(n+127)//128,128,p,b,p.mean(0),p.square().mean(0),a,n,float(factor))
    return a


def split_gram(a):
    # The sample dimension is long. Accumulate the independent partial Grams.
    n = a.shape[-1]
    for block in (256,400,128,500,64):
        if n%block==0 and n>=block*4:
            c = a.reshape(2,-1,n//block,block).transpose(1,2)
            return (c@c.transpose(2,3)).sum(1)
    return torch.stack([x@x.T for x in a.unbind(0)])


def project_fast(p,b,degree=8,geometry="axis",factor=1.,reg=0.,weight=2):
    assert geometry=="axis" and weight==2
    a = pack(p,b,degree,factor)
    n = len(p)
    gram = split_gram(a)
    coeff = torch.empty(a.shape[:2],device=p.device,dtype=p.dtype)
    code = kernel(degree)
    launch(code,"solve",2,32,gram,b.mean(0),coeff,n,float(reg))
    out = torch.empty_like(p)
    launch(code,"eval_field",(n+127)//128,128,a,coeff,out,n)
    return out


def design_numpy(x,d,factor=1.,angular=True):
    xc = x[:,0]-x[:,0].mean()
    t = x[:,1]**2+x[:,2]**2
    u = xc/(np.sqrt(5*np.mean(xc**2))*factor)
    v = t/(2.5*np.mean(t)*factor**2)
    w = 1/(1+u*u+v)
    y = u*np.sqrt(w)
    h = 1-w
    if angular:
        T = np.polynomial.chebyshev.chebvander(1.7*(1+factor**2)*h-1,d//2+1)
        H = [np.ones_like(w),y]
        for i in range(1,d):
            H.append(((2*i+1)*y*H[-1]-i*h*H[-2])/(i+1))
        B = np.column_stack([w*H[i]*T[:,j] for i in range(d+1)
                             for j in range(1+(d-i)//2)])
        A = B.copy()
        A[:,:d//2+1] = T[:,1:]
    else:
        # Independent polynomial basis for the same empirical subspace.
        A = np.column_stack([w*y**i*(v*w)**j for i in range(d+1)
                             for j in range(1+(d-i)//2)])
        B = A
    A = A-A.mean(0)
    R = np.stack([np.sqrt(w)*x[:,i] for i in (1,2)],axis=1)[:,:,None]*B[:,None,:]
    R -= R.mean(0)
    return A,R


def lstsq_projection(x,b,degree,factor=1.,angular=True):
    A,R = design_numpy(x,degree,factor,angular)
    n = len(x)
    B = R.reshape(2*n,-1)
    v = np.linalg.lstsq(A,b[:,0],rcond=None)[0]
    z = np.linalg.lstsq(B,b[:,1:].ravel(),rcond=None)[0]
    return np.column_stack([A@v,(B@z).reshape(n,2)])


def check():
    from .physics import OUT,write,sha,log
    from .pilot import make,read,ORIGINAL
    from .field import raw_simulate
    torch.set_num_threads(1)
    rec = []
    spec = read(ORIGINAL/"protocol.json")
    rng = np.random.default_rng(918123)
    for cell in (0,7):
        case = next(v for v in spec["cases"] if v["cell"]==cell and v["rep"]==0)
        x,inc,c,y = make(case,spec,-1)
        for degree in (4,6,8):
            for cloud in (x.astype(float),y):
                p = double(cloud)
                b = batch_force(p,torch.randperm(len(p),device="cuda",
                          generator=torch.Generator(device="cuda").manual_seed(123)),8)
                b += double(rng.normal(size=(1,3)))
                a = project_fast(p,b,degree)
                q = project_fast(p,a,degree)
                result = a.cpu().numpy()
                ref = lstsq_projection(cloud,b.cpu().numpy(),degree)
                alt = lstsq_projection(cloud,b.cpu().numpy(),degree,angular=False)
                A,R = design_numpy(cloud,degree)
                row = dict(cell=cell,d=degree,rank=2*dimension(degree),
                           err_qr=float(abs(result-ref).max()),equiv=float(abs(alt-ref).max()),
                           max_mean=float(abs(result.mean(0)).max()),
                           idempotence=(a-q).abs().max().item(),
                           condA=float(np.linalg.cond(A)),condR=float(np.linalg.cond(R.reshape(len(R)*2,-1))))
                assert max(row["err_qr"],row["equiv"],row["max_mean"],row["idempotence"])<1e-6,row
                rec.append(row)
            ts = []
            for i in range(4):
                start=time.perf_counter()
                out=raw_simulate(x,inc,c,"project",8,degree,weight=2,projector=project_fast).cpu().numpy()
                ts.append((time.perf_counter()-start)*1e3)
            log(cell,degree,"rms",np.sqrt(np.mean(np.sum((out-y)**2,axis=1))),"ms",ts)
    log("max", {k:max(r[k] for r in rec) for k in rec[0]})
    write(OUT/"projection_checks.json",dict(script=sha(Path(__file__)),rows=rec))


if __name__=="__main__":
    check()
