"""Paired path and independent-cloud distribution diagnostics on the reused 12 points."""
from pathlib import Path
import time
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_response import WORK, OUT, response, brownian, read, write, sha
from scripts.jcp_verify_scores import variants
from scripts.jcp_verify_report import pack

# 16 deterministic, weighted 1D Wasserstein projections. Finite quadrature only.
def directions():
    a,w = np.polynomial.legendre.leggauss(8)
    out = []
    for x,weight in zip(a,w):
        for j in (1,2):
            v = np.array([x,0.,0.])
            v[j] = np.sqrt(1-x*x)
            out.append((v,weight/4))
    return out


def projections(x):
    return np.stack([np.sort(x@v) for v,w in directions()])


def qdist(a,b):
    return np.sqrt(np.array([w for v,w in directions()])@np.mean((a-b)**2,axis=1))


def run():
    folder = WORK/"reuse"
    folder.mkdir(parents=True,exist_ok=True)
    cases = read(OUT/"protocol.json")["cases"]
    models = read(WORK/"models.json")
    assert models["code"]==sha(Path(__file__).with_name("jcp_response.py"))
    model = models["models"]["tangent"]
    coef = np.array(model["coef"])
    version = sha(Path(__file__))
    for sign,mag in (("plus",1),("minus",-1)):
        for i,c in enumerate(cases):
            path = folder/(sign+"_"+c["key"]+".json")
            sources = [OUT/sign/(t["key"]+".npz") for t in (c,cases[i^1])]
            while not all(p.with_suffix(".json").exists() for p in sources):
                time.sleep(10)
            source = [sha(p) for p in sources]
            assert source==[read(p.with_suffix(".json"))["sha256"] for p in sources]
            if path.exists():
                saved = read(path)
                assert saved["version"]==version and saved["source"]==source
                continue
            tick = time.perf_counter()
            with np.load(sources[0]) as f,np.load(sources[1]) as g:
                x = f["initial"]
                ref = f["ref32"].astype(float)
                ref4 = f["ref4"].astype(float)
                other = g["ref32"].astype(float)
            target = c if sign=="plus" else read(OUT/"minus_fit.json")["cases"][i]
            noise = brownian(c)
            qref = projections(other)
            p,d = response(x,c["sigma"],c["mu"],noise,coef)
            z = [sum(noise[k:k+8])/np.sqrt(8) for k in range(0,32,8)]
            pc,dc = response(x,c["sigma"],c["mu"],z,coef)
            np.testing.assert_allclose(pc[:,1:],p[:,1:],atol=1e-12,rtol=0)
            np.testing.assert_allclose(p[:,1:].mean(0),ref[:,1:].mean(0),atol=1e-7,rtol=0)
            pred = {"reference":ref,"free":p,"A4":variants(p,target)["A4K32"],
                    "coarse_response":p+mag*dc,"tangent":p+mag*d}
            rows = []
            for name,y in pred.items():
                err = y-ref
                rows.append(dict(**pack(c),sign=sign,name=name,dx=err[:,0].mean(),
                    path=np.sqrt(np.mean(np.sum(err*err,axis=1))),
                    qcross=qdist(projections(y),qref),
                    xcross=np.sqrt(np.mean((np.sort(y[:,0])-np.sort(other[:,0]))**2)),
                    xpaired=np.sqrt(np.mean((np.sort(y[:,0])-np.sort(ref[:,0]))**2))))
            write(path,dict(version=version,source=source,models=sha(WORK/"models.json"),
                 protocol=sha(OUT/"protocol.json"),rows=rows,
                 coarse_path=np.sqrt(np.mean(np.sum((pc+mag*dc-ref4)**2,axis=1)))))
            print(sign,c["key"],round(rows[1]["path"],6),round(rows[-1]["path"],6),
                  round(time.perf_counter()-tick,2),flush=True)
    write(folder/"done.json",dict(version=version,files={p.name:sha(p) for p in folder.glob("*_p*.json")}))


if __name__=="__main__":
    run()
