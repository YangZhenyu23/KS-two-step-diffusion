"""Exploratory temporal ablation. All-pairs SRA1 reference, no extrapolation."""
from pathlib import Path
import numpy as np
import torch
import time
from .physics import OUT,write,export,sha,input_cloud,log
from .shear_step import integrate,drivers
from .metrics import projected,projection_distance


def run():
    torch.set_num_threads(1)
    rows = []
    for i,(mu,g) in enumerate([(.7,1),(11.2,-1),(4.2,1),(.7,-1)]):
        c = dict(g=g,sigma=192.7,mu=mu,n=4096,T=.02,steps=512,profile="gaussian",
               dim=3,initial_law="ball",kernel="ks",delta=.1,
               initial=78150100+i,noise=78150200+i,rbm=78150400+i)
        x,z = input_cloud(c)
        a = np.random.default_rng(78150300+i).normal(size=z.shape)
        t0 = time.perf_counter()
        ref,_ = integrate(x,z,a,c,"exact","sra1")
        rays = projected(ref,3)
        log("TIME PILOT REF",i,round(time.perf_counter()-t0,1))
        for k in [4,8,16,32,64]:
            w,b = drivers(z,a,k)
            for method in ("exact","p8d8","rbm128","c7m32","cubic32"):
                if k>32 and method=="exact":
                    continue
                if method=="exact":
                    schemes = ("em","split","half","heun","shift","sra1","bridge0","bridge_left",
                               "bridge_nolag","bridge")
                elif method=="p8d8":
                    schemes = ("split","half","shift","sra1","bridge0","bridge")
                else:
                    schemes = ("split","sra1","bridge")
                for s in schemes:
                    t0 = time.perf_counter()
                    pred,n = integrate(x,w,b,c,method,s)
                    sec = time.perf_counter()-t0
                    err = pred-ref
                    rows.append(dict(case=i,mu=mu,g=g,steps=k,calls=n,name=method,scheme=s,
                         path=np.sqrt(np.mean(np.sum(err*err,axis=1))),dx=err[:,0].mean(),
                         axial=np.sqrt(np.mean((np.sort(pred[:,0])-np.sort(ref[:,0]))**2)),
                         sw=projection_distance(projected(pred,3),rays,3),seconds=sec))
            export(OUT/"time_pilot.csv",rows)
            log("TIME PILOT",i,k,len(rows))
    write(OUT/"time_pilot.json",dict(files={k:sha(Path(__file__).with_name(k+".py"))
                      for k in ("time_pilot","shear_step")},scores=sha(OUT/"time_pilot.csv")))
    log("TEMPORAL PILOT DONE")


if __name__=="__main__":
    run()
