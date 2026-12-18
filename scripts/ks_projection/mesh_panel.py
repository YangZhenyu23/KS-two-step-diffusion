"""Supplementary isolated-grid particle-mesh comparisons on the same labeled paths."""
from pathlib import Path
import time
import torch
from .physics import OUT,ROOT,sha,read,write,log
from .panel import PLAN,PANEL,public,inputs,guarded,hash_array,tag,codefiles
from .metrics import cache,metrics
from .mesh import integrate
from .score import load_ref
import numpy as np

DIR = PANEL/"mesh"


def manifest():
    return dict(parent=sha(PLAN),
       code={k:sha(Path(__file__).with_name(k+".py")) for k in ("mesh","metrics","mesh_panel")},
       designs=["cic32","cic64","cubic16","cubic24","cubic32","cubic48","cubic64"],
       design="Supplementary screen after development pilot. All 3D main paths, both signs, "
              "all seven comparisons. Three cubic grids on the 3D secondary panels. "
              "Per-step grid recentering, spacing from parameter envelope enlarged if needed. "
              "No periodic wraparound in occupied cells. Host/device times in this file "
              "are operational diagnostics only, not latency claims.")


def arms(c):
    return [] if c["dim"]==2 else (["cic32","cic64","cubic16","cubic24","cubic32","cubic48","cubic64"]
                   if c["panel"]=="main" else ["cubic24","cubic32","cubic64"])


def perform():
    torch.set_num_threads(1)
    DIR.mkdir(exist_ok=True)
    spec = read(PLAN)
    assert codefiles()==spec["code"]
    path = DIR/"design.json"
    if path.exists():
        assert manifest()==read(path)
    else:
        write(path,manifest())
    ph = sha(path)
    files = {}
    for i,c in enumerate(spec["cases"]):
        methods = arms(c)
        if not methods:
            continue
        other = spec["cases"][i^1]
        src = load_ref(c,sha(PLAN))
        tgt = load_ref(other,sha(PLAN))
        dest = DIR/(c["key"]+".json")
        if not dest.exists():
            tick = time.perf_counter()
            x,z = inputs(c)
            assert src["initial"]==hash_array(x)
            f = [PANEL/"clouds"/(q["key"]+".npz") for q in (c,other)]
            rows = []
            with np.load(f[0]) as a,np.load(f[1]) as b:
                for g in c["magnitudes"]:
                    k = c["steps"]
                    ref = cache(a[tag(c,g,k)],c["dim"])
                    ref2 = cache(b[tag(other,g,k)],c["dim"])
                    for name in methods:
                        order = 2 if name.startswith("cic") else 4
                        m = int(name[-2:])
                        y,count = integrate(x,z,dict(c,g=g),m,order)
                        rows.append(dict(**public(c),g=g,level=k,pred_steps=k,
                           method=name,rebuilds=count,**metrics(y,ref,ref2,c["dim"])))
            sec = time.perf_counter()-tick
            write(dest,dict(protocol=ph,source=src["sha256"],other=tgt["sha256"],rows=rows,seconds=sec))
            log("MESH",c["key"],len(rows),round(sec,2))
        state = read(dest)
        assert state["protocol"]==ph and state["source"]==src["sha256"] and state["other"]==tgt["sha256"]
        files[dest.name] = sha(dest)
    write(PANEL/"mesh_done.json",dict(parent=sha(PLAN),protocol=ph,files=files))
    log("MESH DONE")


if __name__=="__main__":
    guarded(perform,"mesh_lock")
