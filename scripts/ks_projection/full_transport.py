"""Supplementary 3D equal-mass matching on the whole coupled cloud.

All methods use shared Brownian increments. The exact finite empirical distance
is distinct from common-index RMS and from independent-noise distribution error.
This is a new secondary endpoint; it does not replace the original primary.
"""
from pathlib import Path
import sys,time
import scipy
import numpy as np
import torch
from .physics import sha,read,write,OUT,log
from .panel import (PANEL,PLAN,codefiles,inputs,levels,public,guarded,hash_array,tag)
from .score import load_ref,SCORES,manifest as score_manifest
from .mesh_panel import DIR as MESH,manifest as mesh_manifest
from .controls import compute
from .adaptive import simulate
from .mesh import integrate
from .bridge import (DEST as HIST,ARCH,PLAN as HP,arc,SIGNS,cloudpath,SHARED)
from .assignment import match
from scripts.jcp_verify_refs import save_npz

DIR = OUT/"matching_v1"
LOCK = DIR/"design.json"
MAIN = ("p8d8","p32d8","rbm8","rbm128","rbm512","cubic32","cubic64","c5m32","c7m32")
FINE = ("p8d8","p32d8","rbm128","rbm512")
METHOD_FILES = ("adaptive","anchors","assignment","full_transport","bridge")


def design():
    assert codefiles()==read(PLAN)["code"]
    assert score_manifest()==read(SCORES/"design.json")
    assert mesh_manifest()==read(MESH/"design.json")
    return dict(protocol=sha(PLAN),scores=sha(SCORES/"design.json"),mesh=sha(MESH/"design.json"),
            archived=sha(HP),archived_clouds=sha(HIST/"clouds_done.json"),
            code={s:sha(Path(__file__).with_name(s+".py")) for s in METHOD_FILES},
            numpy=np.__version__,scipy=scipy.__version__,torch=str(torch.__version__),
            main=list(MAIN),fine=list(FINE),historical=SHARED,
            role="Additional endpoint after locking the primary and before aggregate review. "
              "Finite empirical equal-mass W2 on whole clouds, same Brownian noise and initial. "
              "Primary panel: all main, both signs, all 8 replicates, matched 32. Matched fine "
              "subset on the nested levels. Original 100000 particle cases: all shared proxies. "
              "No sign pooling. New c5m32 and c7m32 are exploratory general 3D polynomial "
              "projections selected from a separate ten-case development pilot; no claim of "
              "blind selection or dominance over the existing locked primary. Full panel only.",
            pricing="Sparse assignment, restricted dual by difference constraints, exact nearest "
              "column search in 4D per row, no approximation epsilon. Upper from permutation, "
              "lower from row minima and column dual. Absolute mean squared gap <= 1e-15 and "
              "largest reduced-cost defect <= 2e-13. Floating point, not interval arithmetic. "
              "Archive every permutation, dual and the precise predicted cloud for independent "
              "recalculation. No confidence intervals formed from particles.")


def get(path):
    while not path.exists():
        time.sleep(6)
    return read(path)


def meta_file(folder,key):
    return DIR/folder/(key+".json")


def one(folder,key,meta,source,ph,ref,predict,arms,paths=None):
    dest = meta_file(folder,key)
    saved = dest.with_suffix(".npz")
    if dest.exists():
        info = read(dest)
        assert info["design"]==ph and info["source"]==source and info["sha256"]==sha(saved)
        return
    tick = time.perf_counter()
    data,rows = {},[]
    for arm in arms:
        y = predict(arm)
        assert y.dtype==np.float64 and y.shape==ref.shape
        cert,permutation,v = match(ref,y,neighbors=6,max_rounds=100)
        if paths and arm in paths:
            assert abs(cert["path"]-paths[arm])<1.e-10
        if folder=="panel":
            data[arm+"_y"] = y
        data[arm+"_perm"] = permutation.astype(np.int32)
        data[arm+"_v"] = v
        assert meta.get("n",cert["n"])==cert["n"]
        rows.append({**meta,"method":arm,"predicted":hash_array(y),**cert})
    save_npz(saved,data)
    sec = time.perf_counter()-tick
    write(dest,dict(design=ph,source=source,reference=hash_array(ref),sha256=sha(saved),
                    rows=rows,seconds=sec))
    log("FULL MATCH",folder,key,len(rows),round(sec,2))


def on_panel(c,ph):
    rec = load_ref(c,sha(PLAN))
    a = get(SCORES/(c["key"]+".json"))
    b = get(MESH/(c["key"]+".json"))
    assert a["source"]==b["source"]==rec["sha256"]
    x,z = inputs(c)
    assert hash_array(x)==rec["initial"]
    out = []
    with np.load(PANEL/"clouds"/(c["key"]+".npz")) as f:
        for k,w in levels(c,z):
            for g in c["magnitudes"]:
                cc = dict(c,g=g,steps=k)
                key = tag(c,g,k)
                meta = dict(**public(c),g=g,level=k)
                prev = {r["method"]:r["path"] for r in a["rows"]+b["rows"]
                        if r["level"]==r["pred_steps"]==k and r["g"]==g}
                def predict(name):
                    if name.startswith("cubic"):
                        return integrate(x,w,cc,int(name[-2:]),4)[0]
                    if name.startswith("c"):
                        return simulate(x,w,cc,spaces=(name[:2],),mode="pure",m=32)[0]
                    return compute(x,w,cc,name)
                one("panel",key,meta,rec["sha256"],ph,f[key],predict,
                    MAIN if k==32 else FINE,prev)
                out.append(meta_file("panel",key))
    return out


def on_archive(c,sign,ph):
    path,hs = arc(c,sign)
    file = cloudpath(c,sign,0)
    rec = read(file.with_suffix(".json"))
    assert sha(file)==rec["sha256"] and rec["source"]==hs and rec["design"]==sha(HP)
    meta = {k:c[k] for k in ("key","region","rep","sigma","mu")}
    meta.update(panel="archive",level=32,g=SIGNS[sign])
    key = sign+"_"+c["key"]
    with np.load(path) as f,np.load(file) as p:
        one("archive",key,meta,[hs,rec["sha256"]],ph,f["ref32"].astype(float),
            lambda name:p[name],SHARED)
    return meta_file("archive",key)


def run():
    torch.set_num_threads(1)
    for sub in ("archive","panel"):
        (DIR/sub).mkdir(exist_ok=True)
    spec = design()
    if LOCK.exists():
        assert read(LOCK)==spec
    else:
        write(LOCK,spec)
    ph = sha(LOCK)
    log("CERT DESIGN",ph)
    files = {}
    def record(dest):
        files[dest.relative_to(DIR).as_posix()] = sha(dest)
    main = [c for c in read(PLAN)["cases"] if c["panel"]=="main"]
    history = read(ARCH/"protocol.json")["cases"]
    for i,c in enumerate(main):
        for p in on_panel(c,ph):
            record(p)
        if i<len(history):
            for sign in SIGNS:
                record(on_archive(history[i],sign,ph))
    assert len(files)==288
    write(DIR/"done.json",dict(design=ph,files=files))
    log("MATCHES DONE")


if __name__=="__main__":
    DIR.mkdir(exist_ok=True)
    guarded(run,"match_lock",DIR)
