"""Retrospective comparison on exactly the archived 3 x 5000 draws, separately by region and sign."""
from pathlib import Path
import sys
import numpy as np
from .physics import ROOT,sha,read,write,export,log
from .panel import hash_array
from .bridge import DEST,PLAN,SEEDS,SIGNS,N,ARCH,SHARED,INDEPENDENT,arc,cloudpath,design
from .bridge_score import SPEC,DIR,M,ARMS,inputs,manifest
from .paired_statistics import mean,by,common,stack,contrast
from .panel_report import REPORT

WEIGHTS = "Average three 5000 draws and three generator seeds per archived path before comparing " \
          "two paths per fixed parameter cell. No pseudo-replication from draws, seeds or particles."


def collect(limit=None):
    assert read(PLAN)==design() and read(SPEC)==manifest()
    ph = sha(SPEC)
    src = read(DEST/"clouds_done.json")
    assert src["design"]==sha(PLAN) and len(src["files"])==192
    done = read(DEST/"scores_done.json") if limit is None else None
    if done is not None:
        assert done["design"]==ph and len(done["files"])==432
    cases = read(ARCH/"protocol.json")["cases"]
    current = read(ARCH/"scores_done.json")
    free = read(ARCH/"free_control"/"done.json")
    rows,proxy,meta,tests = [],[],[],[]
    for i,c in enumerate(cases[:limit]):
        for sign,g in SIGNS.items():
            key = c["key"]
            oldpath = ARCH/"scores"/sign/(key+".json")
            freepath = ARCH/"free_control"/sign/(key+".json")
            assert sha(oldpath)==current["files"][oldpath.relative_to(ARCH).as_posix()]
            assert sha(freepath)==free["files"][sign+"/"+freepath.name]
            old,oldfree = read(oldpath),read(freepath)
            raw = {(w["seed"],w["draw"],w["mode"],w["arm"]):w["w2"] for w in old["rows"]
                   if w["level"]==32 and w["draw"]>=0 and w["arm"] in ARMS and w["seed"] in SEEDS}
            fref = {(w["seed"],w["draw"],w["steps"],w["arm"]):w["w2"] for w in oldfree["rows"]}
            target = "plus" if sign=="plus" else "adapt"
            base = {k:c[k] for k in ("key","region","rep","sigma","mu")}
            base.update(sign=sign,g=g,cell=key.split("_")[0])
            for s in [0]+SEEDS:
                file = cloudpath(c,sign,s)
                mark = file.with_suffix(".json")
                assert sha(mark)==src["files"][mark.relative_to(DEST).as_posix()]
                info = read(mark)
                assert info["sha256"]==sha(file) and info["source"]==read(
                    (ARCH/sign/(key+".json")))["sha256"]
                assert info["design"]==sha(PLAN)
                oth = cloudpath(c,"minus" if sign=="plus" else "plus",s).with_suffix(".json")
                assert (info["noise"],info["initial"])==(read(oth)["noise"],read(oth)["initial"])
                if not s:
                    continue
                files = inputs(c,cases[i^1],sign,s)
                hashes = {k:sha(p) for k,p in files.items()}
                expected = np.random.default_rng(19000000+100*i+s).standard_normal((32,N,3))
                assert hash_array(expected)==info["noise"]
                del expected
                for d in range(3):
                    path = DIR/sign/(key+f"_s{s}_d{d}.json")
                    assert done is None or sha(path)==done["files"][path.relative_to(DIR).as_posix()]
                    record = read(path)
                    assert record["protocol"]==ph and record["sources"]==hashes
                    assert (record["sign"],record["key"],record["seed"],record["draw"],record["M"])==(
                             sign,key,s,d,M)
                    assert record["solves"]==(15 if sign=="plus" else 20)+(
                          (5 if sign=="plus" else 15) if s==88 and d==0 else 0)
                    assert len(record["rows"])==10 and [r["method"] for r in record["rows"]]==INDEPENDENT+["self","other"]
                    assert len(record["proxy"])==(35 if sign=="plus" else 105)
                    sub = dict(**base,seed=s,draw=d)
                    meta.append(dict(**sub,solves=record["solves"],check=max(record["checks"]),**record["maxima"]))
                    for r in record["rows"]:
                        if r["method"]=="free":
                            assert abs(fref[s,d,32,"raw"]-r["w2"])<2.e-8
                        rows.append(dict(**sub,**r))
                    for a in ARMS:
                        rows.append(dict(**sub,method="mf_"+a,w2=raw[s,d,target,a]))
                        if a!="MF":
                            rows.append(dict(**sub,method="free32_"+a,w2=fref[s,d,32,a]))
                        rows.append(dict(**sub,method="free4_"+a,w2=fref[s,d,4,("raw" if a=="MF" else a)]))
                    for r in record["proxy"]:
                        assert abs(raw[s,d,r["mode"],r["arm"]]-r["archived"])<1.e-12
                        assert abs(r["delta"])<=r["upper"]+1.e-8
                        assert abs(r["replacement"]-r["archived"]-r["delta"])<1.e-12
                        proxy.append(dict(**sub,**r,abs_change=abs(r["delta"])))
        if (i+1)%4==0:
            log("BRIDGE AUDIT",i+1,len(meta))
    return rows,proxy,meta


def aggregate(rows):
    stats,rates,cells = [],[],[]
    for (sign,region),part in by(rows,"sign region").items():
        index = by(part,"method")
        base = dict(sign=sign,region=region)
        for (method,),sub in index.items():
            a,keys = stack(sub,"w2")
            assert a.shape==(6,2) and len(sub)==108
            stats.append(dict(**base,method=method,w2=float(a.mean()),paths=a.size,cells=len(keys),
                 cell_sd=a.mean(1).std(ddof=1),min_cell=a.mean(1).min(),max_cell=a.mean(1).max()))
            for (cell,),lst in by(sub,"cell").items():
                cells.append(dict(**base,cell=cell,sigma=lst[0]["sigma"],mu=lst[0]["mu"],
                                  method=method,w2=mean([v["w2"] for v in lst])))
            if method in ("self","other"):
                continue
            for control in ["p8d8","free","mf_MF","mf_A4","mf_A16","rbm125","other"]:
                if method==control:
                    continue
                s = contrast(sub,index[control,],"w2",paired_reps=control=="other")
                rates.append(dict(**base,candidate=method,control=control,**s))
    return dict(bridge_means=stats,bridge_cells=cells,bridge_contrasts=rates)


def replace_summary(proxy):
    deltas,comparisons,cells = [],[],[]
    name = "sign region mode method"
    for k,group in by(proxy,name).items():
        base = common(name,k)
        for (arm,),z in by(group,"arm").items():
            assert len(z)==108
            deltas.append(dict(**base,arm=arm,draws=len(z),paths=12,
                       **{s:mean([r[s] for r in z]) for s in
                          ("archived","replacement","delta","abs_change","upper","full_path")},
                       max_abs_change=max(r["abs_change"] for r in z)))
        for a,b in (("A4","B4"),("A16","B16"),("A4","A16"),("A4","MF")):
            subset = [r for r in group if r["arm"] in [a,b]]
            records = []
            for (cell,),items in by(subset,"cell").items():
                v = by(items,"arm")
                assert len(v[a,])==len(v[b,])==18
                old = mean([r["archived"] for r in v[b,]])-mean([r["archived"] for r in v[a,]])
                new = mean([r["replacement"] for r in v[b,]])-mean([r["replacement"] for r in v[a,]])
                maxshift = mean([r["upper"] for r in items])*2
                assert abs(new-old)<=maxshift+2e-8
                rec = dict(**base,candidate=a,control=b,cell=cell,sigma=items[0]["sigma"],mu=items[0]["mu"],
                     original_benefit=old,new_benefit=new,change=new-old,
                     old_win=int(old>0),new_win=int(new>0),
                     flip=int(np.sign(old)!=np.sign(new)),guaranteed=int(abs(old)>maxshift+2.e-8),
                     triangle_budget=maxshift)
                records.append(rec)
                cells.append(rec)
            arms = by(subset,"arm")
            obs = {}
            for u,v in [("archived","original"),("replacement","new")]:
                vals = [mean([r[u] for r in arms[i,]]) for i in (a,b)]
                obs[v+"_benefit"] = vals[1]-vals[0]
                obs[v+"_relative"] = 1.-vals[0]/vals[1]
            comparisons.append(dict(**base,candidate=a,control=b,**obs,
                relative_change=obs["new_relative"]-obs["original_relative"],
                cells=len(records),old_wins=sum(r["old_win"] for r in records),
                new_wins=sum(r["new_win"] for r in records),flips=sum(r["flip"] for r in records),
                guaranteed_cells=sum(r["guaranteed"] for r in records),
                max_abs_change=max(abs(r["change"]) for r in records)))
    return dict(bridge_replacement=deltas,bridge_ranks=comparisons,bridge_rank_cells=cells)


def run(limit=None):
    REPORT.mkdir(exist_ok=True)
    rows,proxy,meta = collect(limit)
    if limit is not None:
        log("BRIDGE PARTIAL STRUCTURAL CHECK",len(rows),len(proxy),len(meta))
        return
    assert len(meta)==432 and len(rows)==12960 and len(proxy)==30240
    assert sum(r["solves"] for r in meta)==8040
    all_tables = dict(bridge_scores=rows,bridge_proxy=proxy,bridge_checks=meta,
                      **aggregate(rows),**replace_summary(proxy))
    hashes = {k+".csv":export(REPORT/(k+".csv"),v) for k,v in all_tables.items()}
    report = dict(design=sha(SPEC),code=sha(Path(__file__)),source=sha(DEST/"scores_done.json"),
         files=hashes,independent_rows=len(rows),proxy_rows=len(proxy),n=M,
         direct_solves=sum(r["solves"] for r in meta),
         maxima={k:max(r[k] for r in meta) for k in ("mass","gap","slack","objective","negative","check")},
         uncertainty=WEIGHTS+" With only two physical paths per parameter, all intervals are "
             "descriptive. Draws reuse the same reference. XOR 'other' comparisons reuse the "
             "other reference in the cell and are reduced to one cluster per cell.",
         notes="MF raw plus weights on positive sign, negative weights on negative sign. "
             "free4_MF is legacy naming for raw 4-step noninteracting. self is a resampled "
             "same reference, other refers to another independent realization. Proxy upper "
             "is the matched 5000-index RMS. Guaranteed means a cell's original margin strictly "
             "exceeds twice the mean upper bound with tolerance.")
    write(REPORT/"bridge_audit.json",report)
    log("BRIDGE REPORT DONE",report["direct_solves"],report["maxima"])


if __name__=="__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else None)
