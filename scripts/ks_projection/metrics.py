"""Metrics for explicit coupling, sample geometry and independent-cloud checks."""
from functools import lru_cache
import numpy as np


@lru_cache(None)
def directions(dim):
    if dim==3:
        x,w = np.polynomial.legendre.leggauss(8)
        rays,weights = [],[]
        for a,q in zip(x,w):
            for j in range(4):
                th = np.pi*j/4
                t = np.sqrt(1-a*a)
                rays.append((a,t*np.cos(th),t*np.sin(th)))
                weights.append(q/8)
        v,u = np.array(rays),np.array(weights)
    else:
        th = np.arange(32)*np.pi/32
        v = np.column_stack([np.cos(th),np.sin(th),np.zeros(32)])
        u = np.ones(32)/32
    np.testing.assert_allclose(u.sum(),1.,atol=1e-14)
    np.testing.assert_allclose((v.T*u)@v,np.diag([1/dim,1/dim,1/3 if dim==3 else 0]),atol=1e-13)
    return v,u


def projected(y,dim):
    rays,w = directions(dim)
    return np.sort(rays@y.T,axis=1)


def projection_distance(f,g,dim):
    return np.sqrt(np.mean((f-g)**2,axis=1)@directions(dim)[1])


def moments(y):
    c = y.mean(0)
    r = np.sqrt(np.sum((y-c)**2)/len(y))
    return c,r


def cache(y,dim):
    c,r = moments(y)
    return dict(cloud=y,center=c,radius=r,proj=projected(y,dim),axis=np.sort(y[:,0]))


def metrics(pred,ref,other,dim):
    assert pred.shape==ref["cloud"].shape==other["cloud"].shape
    assert np.isfinite(pred).all()
    if dim==2:
        assert np.all(pred[:,2]==0)
    z = cache(pred,dim)
    e = pred-ref["cloud"]
    squared = np.sum(e*e,axis=1)
    path = np.sqrt(squared.mean())
    u = z["axis"]-ref["axis"]
    v = z["axis"]-other["axis"]
    paired = projection_distance(z["proj"],ref["proj"],dim)
    cross = projection_distance(z["proj"],other["proj"],dim)
    xw = np.sqrt(np.mean(u**2))
    center = z["center"]-ref["center"]
    dr = z["radius"]-ref["radius"]
    lower = np.sqrt(center@center+dr*dr)
    assert max(lower,xw,np.sqrt(dim)*paired)<=path+1e-10
    q = int(.99*(len(u)-1))
    return dict(path=path,path2=path*path,path99=np.sqrt(np.quantile(squared,.99)),
                axial=xw,axial_cross=np.sqrt(np.mean(v**2)),
                paired=paired,cross=cross,dx=center[0],dr=dr,lower=lower,
                tail99=abs(u[q]),tail99_cross=abs(v[q]),
                cross_dx=z["center"][0]-other["center"][0])
