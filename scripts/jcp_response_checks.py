"""CPU-only numerical checks. No full-scale validation labels."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_response import T, WORK, response, read, write, sha


def force(x):
    # unit coupling g=+1 in the paper convention chi=16*pi
    diff = x[:,None,:]-x[None,:,:]
    r2 = (diff*diff).sum(2)
    w = 4*(r2-.01)/(np.sqrt(np.maximum(r2,1e-30))*(r2+.01)**2)
    w[r2==0] = 0.
    return (w[:,:,None]*diff).mean(1)


def oracle(x,inc,sigma,mu,g):
    p = x.copy()
    D = np.zeros_like(p)
    dt = T/len(inc)
    imbalance = 0.
    for noise in inc:
        a = dt*sigma*np.exp(-p[:,1]**2-p[:,2]**2)
        D[:,0] -= 2*a*(p[:,1]*D[:,1]+p[:,2]*D[:,2])
        p[:,0] += a
        f = force(p)
        imbalance = max(imbalance,float(abs(f.mean(0)).max()))
        p += dt*g*f+np.sqrt(2*mu*dt)*noise
        D += dt*f
    return p,(D if g==0 else None),imbalance


def verify():
    rng = np.random.default_rng(356212)
    n = 137
    x = rng.normal(size=(n,3))
    x *= rng.random((n,1))**(1/3)/np.linalg.norm(x,axis=1,keepdims=True)
    coef = np.array(read(WORK/"models.json")["models"]["tangent"]["coef"])
    rows = []
    for sigma,mu in ((81,1.2),(201,9.1)):
        for k in (4,32):
            z = rng.standard_normal((k,n,3))
            p,d,avg = oracle(x,z,sigma,mu,0.)
            y,r = response(x,sigma,mu,z,coef)
            np.testing.assert_allclose(p,y,atol=1e-12,rtol=0)
            assert avg<1e-12 and abs(r[:,1:].mean(0)).max()<1e-12
            q = np.eye(3)
            q[1:,1:] = np.linalg.qr(rng.normal(size=(2,2)))[0]
            perm = rng.permutation(n)
            b,u = response(x[perm]@q,sigma,mu,z[:,perm]@q,coef)
            er = float(np.max(abs(r[perm]@q-u)))
            assert er<1e-12
            h = np.diag([-1.,1.,1.])
            b,u = response(x@h,-sigma,mu,z@h,coef)
            assert np.max(abs(r@h-u))<1e-12
            prev = None
            for eps in (.04,.02,.01,.005,.0025):
                plus = oracle(x,z,sigma,mu,eps)[0]
                minus = oracle(x,z,sigma,mu,-eps)[0]
                fd = np.linalg.norm((plus-minus)/(2*eps)-d)/np.linalg.norm(d)
                defect = np.linalg.norm(plus-p-eps*d)/np.linalg.norm(d)
                rows.append(dict(sigma=sigma,mu=mu,k=k,eps=eps,
                                 relative_central_derivative_error=fd,
                                 normalized_linear_remainder=defect,
                                 error_ratio=(prev/fd if prev else None),
                                 mean_force=avg,equivariance_max_abs=er))
                prev = fd
            print(rows[-1])
            assert rows[-1]["relative_central_derivative_error"]<1e-4
    write(WORK/"checks.json",dict(rows=rows,script=sha(Path(__file__)),
          model=sha(WORK/"models.json"),response=sha(Path(__file__).with_name("jcp_response.py"))))


if __name__=="__main__":
    verify()
