"""Coupled 32-step validation and reversed-sign transfer, with resumable artifacts."""
from pathlib import Path
import contextlib
import ctypes
import json
import os
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import jcp_paired_refs as old
from scripts.jcp_paired_refs import read, write, sha, log, base, N
from scripts.jcp_revision_budget import SUBSET

OUT = base.ROOT / "verification_v1"
SEEDS = [88,89,90]
ARMS = ["MF","R4","B4","B16","P9","A4","A16","A4K32","A16K32","F16"]


def protocol():
    prev = read(old.OUT/"plan.json")
    assert sha(old.OUT/"plan.json") == read(old.OUT/"audit.json")["protocol"]
    assert all(sha(ROOT/k) == v for k,v in prev["code"].items())
    assert prev["training_sha256"] == sha(base.ROOT/"round6_v1/training_moments.csv")
    cases = prev["cases"]
    for i,c in enumerate(cases):
        c.update(bridge32=17000000+i, bridge64=18000000+i,
                 deep=(c["sigma"],c["mu"]) in SUBSET)
        assert sha(old.OUT/"clouds"/(c["key"]+".npz")) == read(old.OUT/"clouds"/(c["key"]+".json"))["sha256"]
    assert sum(c["deep"] for c in cases)==6
    return dict(version=1, previous=sha(old.OUT/"plan.json"), cases=cases,
                training=read(base.ROOT/"round2_v1/plan.json")["training"],
                attraction_seeds=SEEDS, benchmark_seeds=prev["seeds"], arms=ARMS,
                signs={"plus":16*np.pi,"minus":-16*np.pi},
                design="Same 12 pairs x two paths as paired_revision_v1. N=100000, "
                "delta=.1, T=.02, FP64 all pairs, float32 storage, shared initial and "
                "Brownian noise across signs. 4/8/16/32 steps plus 64 on 3 chosen pairs. "
                "Attraction: same 45 train coordinates, 4/16 labels coupled as round6, "
                "seed 88-90 MF from 4-step clouds, 1440000 updates, batch 4096, no selection.",
                primary="plus joint, 32-step reference with original frozen A16 vs B16 "
                "and A4 vs B4. Check effect sizes, order and changes from 16; no continuum claim. "
                "minus joint, same two contrasts after sign-specific fitting; compare frozen "
                "plus weights+coefficients, plus weights with minus moments, and all-minus.",
                secondary="MF and radius, P9. A4,A16 always target grid 16. Separately replace "
                "only free term by grid 32 (A4K32,A16K32). F16 uses only free x and B16 y,z,r. "
                "64-step sensitivity at three points with all those predictions frozen. "
                "Score both shear and joint, no averaging across signs.",
                metric="Particle W2: same paired 3x5000 indices as paired_revision_v1, "
                "one normalized solve per level/draw/shape, direct check A16 on seed88 draw0. "
                "Score 16,32 and available 64, plus 16^3 shared histograms. "
                "Equal weights over cells, replicates, seeds and draws. Report paired seed "
                "2SE as descriptive only. Also full-cloud axial centroid RMSE and RMS radius.",
                code={k:sha(ROOT/k) for k in ("scripts/jcp_verify_refs.py",
                "scripts/ks_fp64_force.py","scripts/jcp_paired_refs.py","fullscale/train.py")})


def save_npz(path, arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def increments(x, c):
    from scripts import cloud_round4 as r4
    z = {}
    z[4],z[8] = r4.t.split_noise(x.shape,c["noise"],c["bridge8"])
    for k in (16,32,64):
        if k==64 and not c["deep"]:
            break
        z[k] = r4.quarter_noise(z[k//2],c[f"bridge{k}"])
    for k,row in z.items():
        np.testing.assert_allclose(sum(row)/np.sqrt(k),sum(z[4])/2,atol=2e-13,rtol=0)
    return z


def validate(spec):
    from scripts import cloud_round4 as r4, ks_fp64_force as fast
    records = []
    rng = np.random.default_rng(4567)
    x = rng.normal(size=(4097,3))
    x[1] = x[0]
    z = [rng.normal(size=x.shape) for _ in range(32)]
    for sign in (1,-1):
        a = fast.simulate(x,207,8.9,z,sign*16*np.pi)
        b = r4.old.simulate_with_noise(x,207,8.9,z,chi=sign*16*np.pi,dt=.02/32)
        records.append(dict(n=len(x),level=32,sign=sign,max_diff=float(np.max(abs(a-b)))))
    for c in (spec["cases"][0],spec["cases"][-1]):
        with np.load(old.OUT/"clouds"/(c["key"]+".npz")) as f:
            x = f["initial"]
            z = increments(x,c)
            for l in (4,16):
                a = fast.simulate(x,c["sigma"],c["mu"],z[l])
                b = f[f"ref{l}"]
                records.append(dict(n=N,key=c["key"],level=l,sign=1,
                    max_diff=float(abs(a-b).max()),n_different=int(np.count_nonzero(a!=b))))
                log("REPLAY",records[-1])
    assert max(row["max_diff"] for row in records) <= 1e-6
    return records


def check_ref(x, ref, mu, coarse):
    assert ref.shape == (N,3) and ref.dtype==np.float32 and np.isfinite(ref).all()
    expected = x[:,1:].mean(0,dtype=float) + np.sqrt(2*mu*.005)*sum(
        a[:,1:].mean(0) for a in coarse)
    np.testing.assert_allclose(ref[:,1:].mean(0,dtype=float),expected,atol=2e-6,rtol=0)


def test_case(c, sign, nets, ph):
    from fullscale.model import sample_two_param
    from scripts.ks_fp64_force import simulate
    import torch
    folder = OUT/sign
    folder.mkdir(exist_ok=True)
    marker = folder/(c["key"]+".json")
    path = marker.with_suffix(".npz")
    if marker.exists():
        info = read(marker)
        assert info["protocol"]==ph and sha(path)==info["sha256"]
        return
    with np.load(old.OUT/"clouds"/path.name) as prev:
        x = prev["initial"]
        data = {"initial":x}
        if sign=="plus":
            data.update({k:prev[k] for k in prev.files if k!="initial"})
    z = increments(x,c)
    times = {}
    for l,row in z.items():
        k = f"ref{l}"
        if k not in data:
            t0 = time.perf_counter()
            data[k] = simulate(x,c["sigma"],c["mu"],row,(1 if sign=="plus" else -1)*16*np.pi)
            times[k] = time.perf_counter()-t0
            log("SIM",sign,c["key"],l,round(times[k],2))
        check_ref(x,data[k],c["mu"],z[4])
    for s,net in nets.items():
        y = sample_two_param(net,torch.from_numpy(x),c["sigma"],c["mu"]).numpy()
        assert y.shape==(N,3) and np.isfinite(y).all()
        data[f"mf{s}"] = y
    save_npz(path,data)
    write(marker,dict(protocol=ph,sha256=sha(path),seconds=times,sign=sign,key=c["key"]))


def train_data(spec, ph):
    from fullscale import grid, train
    from fullscale.generate import array_sha256
    from scripts.ks_fp64_force import simulate
    from scripts.cloud_round3 import split_noise
    from scripts.cloud_round4 import quarter_noise
    from scripts.jcp_paired_scores import moments
    folder = OUT/"train_minus"/"clouds"
    folder.mkdir(exist_ok=True,parents=True)
    old_train = base.load("round6_v1/training_moments.csv")
    rows = []
    cells = [c for c in grid.full_grid() if c.key in spec["training"]]
    assert [c.key for c in cells]==spec["training"] and len(cells)==45
    for i,cell in enumerate(cells):
        path = folder/(cell.key+".npz")
        marker = path.with_suffix(".json")
        if not marker.exists():
            payload = train.load_cell(cell)
            x = payload["clouds"]["initial"]
            assert old_train[i]["key"]==cell.key
            assert array_sha256(payload["clouds"]["reference"])==old_train[i]["ref4_sha256"]
            seed = int(payload["meta"]["noise_seed"])
            z,h = split_noise(x.shape,seed,8000000+i)
            q = quarter_noise(h,8100000+i)
            data = {"initial":x,"meta":json.dumps(dict(chi=-grid.CHI,noise_seed=seed,key=cell.key,dt=.005))}
            t0 = time.perf_counter()
            rec = dict(key=cell.key,sigma=cell.sigma,mu=cell.mu)
            for l,incr,k in [(4,z,"reference"),(16,q,"fine")]:
                y = simulate(x,cell.sigma,cell.mu,incr,-grid.CHI)
                check_ref(x,y,cell.mu,z)
                c,r = moments(y)
                rec.update({f"c{l}_{a}":v for a,v in zip("xyz",c)})
                rec[f"r{l}"] = r
                data[k] = y
            save_npz(path,data)
            write(marker,dict(protocol=ph,sha256=sha(path),row=rec,seconds=time.perf_counter()-t0))
            log("TRAIN CLOUD",i+1,cell.key,round(time.perf_counter()-t0,2))
        info = read(marker)
        assert info["sha256"]==sha(path) and info["protocol"]==ph
        rows.append(info["row"])
    cases = [dict(c) for c in spec["cases"]]
    coeff = old.fit_targets(rows,cases)
    expected = read(base.ROOT/"round6_v1/attractive/summary.json")["physical_coefficients"]
    err = float(np.max(abs(np.asarray(coeff["B4"])-expected)))
    log("MINUS B4 coefficient replay max difference",err)
    assert err<2e-5
    write(OUT/"minus_fit.json",dict(protocol=ph,rows=rows,cases=cases,coeff=coeff,replay_error=err))
    return cells


def train_nets(cells, ph):
    from fullscale import train, grid
    nets = {}
    for s in SEEDS:
        folder = OUT/"models"/str(s)
        folder.mkdir(exist_ok=True,parents=True)
        pt = folder/"mf_two_param.pt"
        marker = folder/"ready.json"
        if not marker.exists():
            log("TRAIN",s)
            with (folder/"train.log").open("w") as stream,contextlib.redirect_stdout(stream):
                train.train_two_param(cells,grid.Config(device="cuda",chi=-grid.CHI),folder,
                    steps=1440000,batch_size=4096,seed=s,conditioning="log10",
                    cuda_graph=True,data_dir=OUT/"train_minus")
            record = read(folder/"training_log.json")
            assert np.isfinite(record["rows"][-1]["loss"])
            write(marker,dict(protocol=ph,sha256=sha(pt),seconds=record["seconds"]))
        info = read(marker)
        assert info["protocol"]==ph and info["sha256"]==sha(pt)
        net,m = train.load_two(pt,"cuda")
        assert m["seed"]==s and m["step"]==1440000 and m["cells"]==[c.key for c in cells]
        nets[s] = net
        log("TRAINED",s,info["seconds"])
    return nets


def main():
    import torch
    torch.set_num_threads(1)
    spec = protocol()
    path = OUT/"protocol.json"
    if path.exists():
        assert read(path)==spec
    else:
        write(path,spec)
    ph = sha(path)
    log("FROZEN",ph)
    t0 = time.perf_counter()
    if not (OUT/"replay.json").exists():
        write(OUT/"replay.json",dict(protocol=ph,tests=validate(spec)))
    assert read(OUT/"replay.json")["protocol"]==ph
    for sign in ("plus","minus"):
        nets = {} if sign=="plus" else train_nets(train_data(spec,ph),ph)
        for i,c in enumerate(spec["cases"]):
            test_case(c,sign,nets,ph)
            log("READY",sign,i+1,"/ 24",round(time.perf_counter()-t0))
    files = list(OUT.glob("*/p*.json"))+list(OUT.glob("models/*/ready.json"))
    files += [OUT/"minus_fit.json",OUT/"replay.json"]+list(OUT.glob("train_minus/clouds/*.json"))
    write(OUT/"refs_done.json",dict(protocol=ph,torch=str(torch.__version__),
        cuda=torch.version.cuda,numpy=np.__version__,gpu=torch.cuda.get_device_name(0),
        files={f.relative_to(OUT).as_posix():sha(f) for f in files}))
    log("DONE")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if os.name=="nt":
        import msvcrt
        lock=(OUT/"gpu.tmp").open("a+b")
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            lock.close()
