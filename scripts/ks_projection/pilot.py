"""Exploration on pre-existing cases only. This panel is never used for confirmation."""
import time
from .physics import ORIGINAL,OUT,sha,read,write,export,torch,np,log
from .field import raw_simulate
from scripts.jcp_response_blind import input_data


def make(c,spec,g):
    x,z = input_data(c,spec)
    i = int(c["key"][1:])
    with np.load(ORIGINAL/f"c{i-i%2:03d}.npz") as old:
        y = old[c["key"]+"_"+str(g)+"_32"].astype(float)
    condition = dict(c,g=g,steps=32,n=len(x))
    return x,z,condition,y


def main():
    torch.set_num_threads(1)
    spec = read(ORIGINAL/"protocol.json")
    diag = []
    for cell in (0,7,4,3,5,6,1,2):
        c = next(t for t in spec["cases"] if t["cell"]==cell and t["rep"]==0 and t["h"]==1)
        for g in (1,-1,-2):
            x,z,par,y = make(c,spec,g)
            results = []
            tests = [("rbm",b,0,1,1.) for b in (4,8,32,128)]
            tests += [("project",8,d,1,1.) for d in (2,3,4,5,6,7,8)]
            tests += [("project",8,6,2,1.),("project",8,8,2,1.),("project",8,6,1,.65),
                      ("project",8,6,1,1.6),("project",4,6,1,1.),("project",32,6,1,1.)]
            for method,b,d,w,a in tests:
                t = time.perf_counter()
                pred = raw_simulate(x,z,par,method,batch=b,degree=d,factor=a,weight=w).cpu().numpy()
                ms = 1000*(time.perf_counter()-t)
                e = pred-y
                row = dict(cell=cell,g=g,mu=c["mu"],sigma=c["sigma"],method=method,b=b,d=d,
                           weight=w,scale=a,ms=ms,path=np.sqrt(np.mean(np.sum(e**2,axis=1))),
                           dx=e[:,0].mean(),xw=np.sqrt(np.mean((np.sort(pred[:,0])-np.sort(y[:,0]))**2)))
                assert np.isfinite(pred).all()
                results.append(row)
            diag.extend(results)
            log(cell,g,[round(r["path"]*1e3,3).item() for r in results],
                [round(r["ms"],2) for r in results[:8]])
            export(OUT/"pilot.csv",diag)
    log("PILOT DONE",len(diag))


if __name__=="__main__":
    main()
