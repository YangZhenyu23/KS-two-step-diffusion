"""Same-driver comparison methods. Extra probes do not consume the update permutation."""
import math
import numpy as np
import torch
from .physics import double, batch_force, shear
from .field import raw_simulate,project
from .fast import project_fast
from scripts.jcp_response_timing import tangent_torch


def generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def estimate_control(p,k,c,m,rng):
    first = torch.randperm(len(p),device=p.device,generator=rng)
    second = torch.randperm(len(p),device=p.device,generator=rng)
    a = batch_force(p,first,m,c["delta"],c["kernel"])
    b = batch_force(p,second,m,c["delta"],c["kernel"])
    if k=="cv":
        # beta is the trace covariance of two batch differences divided by
        # the corresponding variance for the linear pair kernel.
        h = batch_force(p,first,m,c["delta"],"linear")-batch_force(p,second,m,c["delta"],"linear")
        return ((a-b)*h).sum()/h.square().sum().clamp_min(1e-30)
    if k=="scalar":
        # Plug-in scale for one-step force MSE. This is not a reproduction of
        # a Bernstein-certified rule. It is a separate, uncertified benchmark.
        signal = (a*b).sum()
        total = .5*(a.square().sum()+b.square().sum())
        return (signal/total.clamp_min(1e-30)).clamp(0.,1.)
    raise ValueError(k)


def estimate_simulate(x,z,c,name,m=8):
    p = double(x).clone()
    z = double(z)
    rng = generator(c["rbm"])
    probes = generator(c["rbm"]+500000)
    dt = c["T"]/len(z)
    rate = math.sqrt(2*c["mu"]*dt)
    for w in z:
        shear(p,c["sigma"]*dt,c["profile"])
        coeff = estimate_control(p,name,c,m,probes)
        perm = torch.randperm(len(p),device=p.device,generator=rng)
        b = batch_force(p,perm,m,c["delta"],c["kernel"])
        if name=="cv":
            linear = batch_force(p,perm,m,c["delta"],"linear")
            b = b-coeff*(linear-4*(p-p.mean(0)))
        elif name=="scalar":
            b = coeff*b
        else:
            raise ValueError(name)
        p = p+dt*c["g"]*b+rate*w
    return p


def compute(x,z,c,name,coef=None):
    if name.startswith("rbm"):
        b = int(name[3:])
        y = raw_simulate(x,z,c,"rbm",b)
    elif name=="free":
        y = raw_simulate(x,z,c,"free")
    elif name in ("cv8","scalar8"):
        y = estimate_simulate(x,z,c,name[:-1])
    elif name.startswith("cart"):
        degree = int(name[4:])
        y = raw_simulate(x,z,c,"project",8,degree,"general")
    elif name.startswith("p"):
        m,degree = map(int,name[1:].split("d"))
        y = raw_simulate(x,z,c,"project",m,degree,weight=2,projector=project_fast)
    elif name=="tangent":
        assert coef is not None and c["dim"]==3 and c["kernel"]=="ks" and c["profile"]=="gaussian"
        assert c["initial_law"]=="ball" and c["delta"]==.1
        h = c["T"]/.02
        return tangent_torch(x,c["sigma"]*h,c["mu"]*h,z,c["g"]*h,coef)
    else:
        raise ValueError(name)
    return y.cpu().numpy()
