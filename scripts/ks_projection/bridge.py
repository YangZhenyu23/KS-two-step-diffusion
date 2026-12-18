"""Revisit the archived 100,000-particle study. New runs never use archived endpoints for prediction."""
from pathlib import Path
import time
import sys
import numpy as np
import torch
from .physics import OUT,ORIGINAL,ROOT,sha,read,write,log
from .panel import guarded,hash_array
from .controls import compute
from .mesh import integrate
from scripts.jcp_verify_refs import OUT as ARCH,SEEDS,N,increments,save_npz
from scripts.jcp_verify_free import free

DEST = OUT/"bridge_v1"
DRIVERS = ["independent","shared"]
INDEPENDENT = ["p8d8","p32d8","rbm8","rbm125","tangent","cubic32","cubic64","free"]
SHARED = ["p8d8","rbm8","rbm125","cubic32","cubic64"]
SIGNS = {"plus":1,"minus":-1}
PLAN = DEST/"design.json"


def design():
    return dict(archive=sha(ARCH/"protocol.json"),coef=sha(ORIGINAL/"protocol.json"),
                minus=sha(ARCH/"minus_fit.json"),scored=sha(ARCH/"scores_done.json"),
                free_scores=sha(ARCH/"free_control"/"done.json"),
                code={k:sha(Path(__file__).with_name(k+".py")) for k in
                      ["bridge","mesh","physics","field","fast","controls","panel"]},
                previous={k:sha(ROOT/"scripts"/(k+".py")) for k in
                         ["jcp_verify_refs","jcp_verify_free","jcp_verify_scores",
                          "jcp_response_timing","jcp_paired_scores","cloud_round4"]},
                cases=24,N=N,signs=SIGNS,seeds=SEEDS,independent=INDEPENDENT,shared=SHARED,
                status="Retrospective transfer of fixed algorithms. All archived cases included. "
                "No re-training or estimation from these targets. This is not a fresh holdout.",
                prediction="Independent Brownian draws on the same archived initial cloud, "
                "identical to archived free32 with seeds 19000000+100*i+s. Permutations use "
                "51000000+100*i+s. Three replicates per initial cloud. Free32 stored at "
                "the archived float32 precision. New integrators retain float64. RBM125 is "
                "a near 128 comparator since 100000 is divisible by 125 and not by 128.",
                proxy="Shared archived initial and Brownian path, in-place reference replacement "
                "without changing any predictions or calibration. One proxy per archived reference. "
                "Permutation seed 52000000+i. Comparisons use the same three draws per seed.",
                software=dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda))


def describe(c,i,sign,s):
    return dict(n=N,sigma=c["sigma"],mu=c["mu"],steps=32,T=.02,delta=.1,dim=3,
                g=SIGNS[sign],kernel="ks",profile="gaussian",initial_law="ball",
                rbm=51000000+100*i+s if s else 52000000+i)


def arc(c,sign):
    f = ARCH/sign/(c["key"]+".npz")
    src = read(f.with_suffix(".json"))
    assert src["protocol"]==sha(ARCH/"protocol.json") and src["sha256"]==sha(f)
    return f,src["sha256"]


def cloudpath(c,sign,s):
    return DEST/sign/(c["key"]+("_shared" if s==0 else f"_s{s}")+".npz")


def solve_one(c,i,sign,x,z,s,ph,coef,source):
    dest = cloudpath(c,sign,s)
    marker = dest.with_suffix(".json")
    if marker.exists():
        rec = read(marker)
        assert rec["design"]==ph and rec["source"]==source and rec["sha256"]==sha(dest)
        return
    t0 = time.perf_counter()
    cf = describe(c,i,sign,s)
    data = {}
    for k in (INDEPENDENT if s else SHARED):
        if k.startswith("cubic"):
            y,_ = integrate(x,z,cf,int(k[-2:]),4)
        elif k=="free":
            y = free(x,c,19000000+100*i+s)[32]
            test = compute(x,z,cf,"free")
            np.testing.assert_allclose(y,test,rtol=0,atol=1e-6)
        else:
            y = compute(x,z,cf,k,coef)
        assert y.dtype==np.float64 and y.shape==(N,3) and np.isfinite(y).all()
        expected = x[:,1:].mean(0,dtype=float)+np.sqrt(2*c["mu"]*.02/32)*z[:,:,1:].sum(0).mean(0)
        np.testing.assert_allclose(y[:,1:].mean(0),expected,atol=1e-7 if k=="free" else 1e-10,rtol=0)
        data[k] = y
    save_npz(dest,data)
    sec = time.perf_counter()-t0
    write(marker,dict(design=ph,source=source,initial=hash_array(x),noise=hash_array(z),
                      sha256=sha(dest),seconds=sec,sign=sign,seed=s))
    log("BRIDGE",sign,c["key"],s,round(sec,2))


def run():
    torch.set_num_threads(1)
    cases = read(ARCH/"protocol.json")["cases"]
    assert len(cases)==24 and N==100000 and SEEDS==[88,89,90]
    manifest = design()
    if PLAN.exists():
        assert read(PLAN)==manifest
    else:
        write(PLAN,manifest)
    ph = sha(PLAN)
    log("DESIGN",ph)
    coef = read(ORIGINAL/"protocol.json")["models"]["tangent"]["coef"]
    files = {}
    for sign in SIGNS:
        (DEST/sign).mkdir(exist_ok=True)
    for i,c in enumerate(cases):
        records = {k:arc(c,k) for k in SIGNS}
        with np.load(records["plus"][0]) as f,np.load(records["minus"][0]) as h:
            x = f["initial"]
            np.testing.assert_array_equal(x,h["initial"])
        assert x.dtype==np.float32
        for s in SEEDS+[0]:
            z = (np.random.default_rng(19000000+100*i+s).standard_normal((32,N,3))
                 if s else np.ascontiguousarray(increments(x,c)[32],dtype=float))
            assert z.shape==(32,N,3)
            for sign in SIGNS:
                solve_one(c,i,sign,x,z,s,ph,coef,records[sign][1])
                marker = cloudpath(c,sign,s).with_suffix(".json")
                files[marker.relative_to(DEST).as_posix()] = sha(marker)
    write(DEST/"clouds_done.json",dict(design=ph,files=files))
    log("BRIDGE CLOUDS DONE")


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    guarded(run,"producer_lock",DEST)
