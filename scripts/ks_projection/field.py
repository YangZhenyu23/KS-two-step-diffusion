"""Compute a centered empirical force fit from a random-batch sample."""
import time
import math
import numpy as np
import torch
from .physics import batch_force,full_force,shear,double,launch

def cheb(x,k):
    terms = [torch.ones_like(x),x]
    for _ in range(2,k+1):
        terms.append(2*x*terms[-1]-terms[-2])
    return terms


def axis_geometry(p,degree=5,factor=1.,weight=1):
    # Rotation/reflection equivariance in transverse coordinates, translation in x.
    # The two coordinate scales follow the current sample, not a reference answer.
    x = p[:,0]-p[:,0].mean()
    t = p[:,1].square()+p[:,2].square()
    u = x*torch.rsqrt(5*x.square().mean().clamp_min(1e-20))/factor
    d = t/(2.5*t.mean().clamp_min(1e-20)*factor**2)
    w = (1+u.square()+d).reciprocal()
    r = torch.sqrt(w)
    xs,vs = cheb(u*r,degree),cheb(2*d*w-1,degree)
    X = torch.stack([a*vs[j]*w for i,a in enumerate(xs)
                     for j in range(1+(degree-i)//weight)],dim=1)
    R = X*r[:,None]
    return [X],[R*p[:,1:2],R*p[:,2:3]]


def general_geometry(p,degree=3,factor=1.,weight=1):
    centered = p-p.mean(0)
    n = centered*torch.rsqrt(5*centered.square().mean(0).clamp_min(1e-20))/factor
    w = (1+n.square().sum(dim=1)).reciprocal()
    b = n*torch.sqrt(w)[:,None]
    us,vs,ws = [cheb(v,degree) for v in b.unbind(1)]
    return torch.stack([us[i]*vs[j]*ws[k]*w for i in range(degree+1)
                        for j in range(degree-i+1) for k in range(degree-i-j+1)],dim=1)


def matrix_fit(x,y,reg=0.):
    gram = x.T@x
    if reg:
        gram.diagonal().mul_(1+reg)
    coeff,info = torch.linalg.solve_ex(gram,x.T@y)
    return x@coeff


def project(p,b,degree=5,geometry="axis",factor=1.,reg=0.,weight=1):
    assert b.shape==p.shape
    if geometry=="general":
        x = general_geometry(p,degree,factor)
        x = x-x.mean(0)
        return matrix_fit(x,b,reg)
    assert geometry=="axis"
    fx,fy = axis_geometry(p,degree,factor,weight)
    X = fx[0]-fx[0].mean(0)
    Z = torch.cat([f-f.mean(0) for f in fy],dim=0)
    ux = matrix_fit(X,b[:,0:1],reg)
    ur = matrix_fit(Z,b[:,1:].T.reshape(-1,1),reg)
    return torch.cat([ux,ur.reshape(2,len(b)).T],dim=1)


def raw_simulate(x,z,c,method,batch=8,degree=5,geometry="axis",factor=1.,reg=0.,weight=1,
                 batch_seed=None,shrinkage=1.,mix=0.,projector=project,save_steps=None):
    p = double(x).clone()
    z = double(z)
    assert p.shape==z.shape[1:] and z.shape[0]==c["steps"]
    dt = c.get("T",.02)/len(z)
    q = math.sqrt(2*c["mu"]*dt)
    k = c.get("kernel","ks")
    delta = float(c.get("delta",.1))
    g = c["g"]
    rng = torch.Generator(device="cuda").manual_seed(c["rbm"] if batch_seed is None else batch_seed)
    n = len(p)
    for j,w in enumerate(z):
        shear(p,c["sigma"]*dt,c.get("profile","gaussian"))
        if save_steps is not None and j in save_steps:
            save_steps[j] = p.clone()
        if method=="free":
            p += q*w
            continue
        if method=="exact":
            f = full_force(p,delta,k)
        else:
            if method=="project_exact":
                b = full_force(p,delta,k)
            else:
                perm = torch.randperm(n,device=p.device,generator=rng)
                b = batch_force(p,perm,batch,delta,k)
            if method=="rbm":
                f = shrinkage*b if shrinkage!=1. else b
            elif method in ("project","project_exact"):
                f = projector(p,b,degree,geometry,factor,reg,weight)
                if mix:
                    f = f+mix*(b-f)
            else:
                raise ValueError(method)
        p = p+(g*dt)*f+q*w
    return p
