"""Scoring the locked physics panel. No coefficient estimation from references."""
from pathlib import Path
import time
import sys
import numpy as np
import torch
from .physics import ORIGINAL, OUT, ROOT, sha, read, write, log
from .panel import (PANEL,PLAN,guarded,codefiles,inputs,levels,public,tag,hash_array)
from .controls import compute
from .metrics import metrics,cache
SCORES = PANEL/"scores"
METHODS = ("free","rbm8","rbm32","rbm128","rbm256","rbm512",
           "p8d8","p8d4","p2d8","p32d8","cart3","cv8","scalar8")
SECOND = ("free","rbm8","rbm128","rbm512","p8d8","p8d4","p32d8","cart3","cv8","scalar8")
DEEP = ("rbm8","rbm128","rbm512","p8d8","p32d8")


def arms(c,k):
    if k!=c["steps"]:
        return DEEP
    return (METHODS if c["panel"] in ["main","size"] else SECOND)+(
           ("tangent",) if c["panel"] in ("main","size","long","double") else ())


def manifest():
    return dict(protocol=sha(PLAN),tangent=sha(ORIGINAL/"protocol.json"),
                code={k:sha(Path(__file__).with_name(k+".py"))
                      for k in ("controls","metrics","score")},
                extras={k:sha(ROOT/"scripts"/k) for k in ("jcp_response_timing.py","jcp_response.py")},
                main=list(METHODS)+["tangent"],secondary=list(SECOND),deep=list(DEEP),
                estimator="projected trial field evaluated at current positions, centered within "
                    "the current cloud. No reference input. p8d8 is the only primary candidate. "
                    "Relative improvements use one minus ratio of means, not mean of ratios.",
                metrics="Path is RMS of same-index differences, an upper bound for empirical W2. "
                    "Paired projection quadrature and independent-cloud cross quadrature are "
                    "RMS of one-dimensional sorted empirical W2 along 32 directions. Also exact "
                    "axial W2, centroid, radius and tail quantile. Rep i vs i xor 1 for cross. "
                    "Finite quadrature is not exact 3D W2. Matched levels plus frozen coarse on finer.",
                controls="rbm8/32/128/256/512 are unbiased raw random batches. cv8 uses two "
                    "independent probes per step for a linear pair control variate. scalar8 "
                    "uses the same probes for a clipped scalar plug-in. Neither claims to "
                    "reproduce a paper's full tuning or data-dependent guarantee. cart3 is a "
                    "degree-three Cartesian polynomial control with centered basis. Tangent "
                    "is the fixed four-step force response trained only on original positive labels.")


def load_ref(c,ph):
    src = PANEL/"clouds"/(c["key"]+".json")
    while not src.is_file():
        time.sleep(10)
    info = read(src)
    assert info["protocol"]==ph and info["sha256"]==sha(src.with_suffix(".npz"))
    return info


def evaluate(c,other,label,coef):
    dest = SCORES/(c["key"]+".json")
    src,tgt = load_ref(c,label["protocol"]),load_ref(other,label["protocol"])
    if dest.exists():
        prior = read(dest)
        assert prior["source"]==src["sha256"] and prior["other"]==tgt["sha256"]
        assert prior["version"]==sha(SCORES/"design.json")
        return
    assert (c["rep"]^1)==other["rep"] and other["panel"]==c["panel"] and c["levels"]==other["levels"]
    x,z = inputs(c)
    assert src["initial"]==hash_array(x)
    index = {r["key"]:r for r in src["rows"]}
    files = [PANEL/"clouds"/(u["key"]+".npz") for u in [c,other]]
    rows = []
    frozen = {}
    t0 = time.perf_counter()
    with np.load(files[0]) as f,np.load(files[1]) as h:
        for k,noise in levels(c,z):
            for g in c["magnitudes"]:
                cc = dict(c,steps=k,g=g)
                key = tag(c,g,k)
                assert index[key]["noise"]==hash_array(noise)
                dim = c["dim"]
                assert hash_array(f[key])==index[key]["cloud"]
                ref = cache(f[key],dim)
                ref2 = cache(h[tag(other,g,k)],dim)
                meta = dict(**public(c),g=g,level=k)
                rows.append(dict(**meta,method="reference",pred_steps=k,
                                 **metrics(ref["cloud"],ref,ref2,dim)))
                for arm in arms(c,k):
                    y = compute(x,noise,cc,arm,coef)
                    rows.append(dict(**meta,method=arm,pred_steps=k,**metrics(y,ref,ref2,dim)))
                    if k==c["steps"] and len(c["levels"])>1 and arm in DEEP:
                        frozen[arm,g] = y
                    if k!=c["steps"]:
                        rows.append(dict(**meta,method=arm,pred_steps=c["steps"],
                            **metrics(frozen[arm,g],ref,ref2,dim)))
    sec = time.perf_counter()-t0
    write(dest,dict(source=src["sha256"],other=tgt["sha256"],version=sha(SCORES/"design.json"),
                    seconds=sec,rows=rows))
    log("SCORED",c["key"],len(rows),round(sec,2))


def run():
    torch.set_num_threads(1)
    plan = read(PLAN)
    assert plan["code"]==codefiles()
    SCORES.mkdir(exist_ok=True)
    spec = SCORES/"design.json"
    label = manifest()
    if spec.exists():
        assert label==read(spec)
    else:
        write(spec,label)
    log("SCORER",sha(spec))
    coef = read(ORIGINAL/"protocol.json")["models"]["tangent"]["coef"]
    cases = plan["cases"]
    files = {}
    for i,c in enumerate(cases):
        evaluate(c,cases[i^1],label,coef)
        path = SCORES/(c["key"]+".json")
        files[path.name] = sha(path)
    write(PANEL/"scores_done.json",dict(protocol=sha(PLAN),design=sha(spec),files=files))
    log("SCORES DONE")


if __name__=="__main__":
    guarded(run,"score_lock")
