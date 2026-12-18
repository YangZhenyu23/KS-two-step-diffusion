"""Audit the separate interaction-free experiment and pair its scores to MF."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_verify_free import DEST, OUT, STEPS, ARMS, SEEDS, sha, read, write
from scripts.jcp_verify_report import stats, pack


def export(name,data):
    path = DEST/(name+".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)
    return sha(path)


def collect(sign,c):
    name = c["key"]+".json"
    free = read(DEST/sign/name)
    mf = read(OUT/"scores"/sign/name)
    assert mf["sources"][sign]==free["sources"]["cloud"]==sha((OUT/sign/name).with_suffix(".npz"))
    assert mf["protocol"]==sha(OUT/"protocol.json")
    assert free["protocol"]==sha(DEST/"protocol.json")
    if sign=="minus":
        assert free["sources"]["fit"]==mf["sources"]["fit"]
    mode = "plus" if sign=="plus" else "adapt"
    index = {(r["seed"],r["draw"],r["arm"]):r for r in mf["rows"] if r["mode"]==mode
             and r["level"]==32 and r["draw"]>=0 and r["seed"] in SEEDS}
    rows = []
    for x in free["rows"]:
        mf_arm = "MF" if x["arm"]=="raw" else x["arm"]
        y = index[x["seed"],x["draw"],mf_arm]
        rows.append(dict(**pack(c),sign=sign,backbone="free"+str(x["steps"]),seed=x["seed"],
                         draw=x["draw"],arm=x["arm"],w2=x["w2"],floor=x["floor"]))
        if x["steps"]==4:
            rows.append(dict(**pack(c),sign=sign,backbone="MF",seed=x["seed"],
                             draw=x["draw"],arm=x["arm"],w2=y["w2"],floor=y["floor"]))
    assert len(rows)==189
    return rows,free


def summary(detail):
    groups = defaultdict(list)
    for r in detail:
        groups[r["sign"],r["region"],r["backbone"],r["arm"]].append(r)
    summary,paired,points = [],[],[]
    for sign,region in sorted({key[:2] for key in groups}):
        meta = dict(sign=sign,region=region)
        mats = {}
        for model in ("MF","free4","free32"):
            for key in ARMS:
                arm = "raw" if key=="MF" else key
                rows = sorted(groups[sign,region,model,arm],
                              key=lambda r:(r["sigma"],r["mu"],r["rep"],r["seed"],r["draw"]))
                assert len(rows)==108
                w = np.array([r["w2"] for r in rows]).reshape(6,2,3,3).mean(axis=3)
                mats[model,arm] = w
                summary.append(dict(**meta,backbone=model,arm=arm,w2=w.mean(),
                                    floor=np.mean([r["floor"] for r in rows])))
                pairs = sorted({(r["sigma"],r["mu"]) for r in rows})
                for i,(s,m) in enumerate(pairs):
                    points.append(dict(**meta,sigma=s,mu=m,backbone=model,arm=arm,w2=w[i].mean()))
        def contrast(b,a):
            paired.append(dict(**meta,before=b[0]+"_"+b[1],after=a[0]+"_"+a[1],
                               **stats(mats[b],mats[a])))
        for model in ("free4","free32"):
            for arm in ("raw","A4","A16","A4K32","A16K32"):
                contrast(("MF",arm),(model,arm))
            for arm in ("A4","A16"):
                contrast((model,"raw"),(model,arm))
                contrast((model,"B"+arm[1:]),(model,arm))
                contrast(("MF",arm),(model,"raw"))
    return summary,paired,points


def main():
    plan = read(DEST/"protocol.json")
    assert plan["version"]==sha(Path(__file__).with_name("jcp_verify_free.py"))
    assert plan["parent"]==sha(OUT/"protocol.json")
    assert plan["scorer"]==sha(Path(__file__).with_name("jcp_verify_scores.py"))
    done = read(DEST/"done.json")
    assert done["protocol"]==sha(DEST/"protocol.json") and len(done["files"])==48
    assert read(OUT/"audit.json")["protocol"]==plan["parent"]
    allrows,records = [],[]
    for sign in ("plus","minus"):
        for c in read(OUT/"protocol.json")["cases"]:
            rel = sign+"/"+c["key"]+".json"
            assert done["files"][rel]==sha(DEST/rel)
            rows,record = collect(sign,c)
            allrows.extend(rows)
            records.append(record)
    totals,paired,points = summary(allrows)
    files = {name+".csv":export(name,rows) for name,rows in (
             ("detail",allrows),("regional",totals),("paired",paired),("conditions",points))}
    audit = dict(protocol=done["protocol"],report=sha(Path(__file__)),files=files,
                 max_gap=max(r["gap"] for r in records),max_mass=max(r["mass"] for r in records),
                 checks=sum(len(r["checks"]) for r in records),
                 max_direct=max(max(r["checks"]) for r in records),solves=sum(r["solves"] for r in records))
    write(DEST/"audit.json",audit)
    print(audit)
    for r in totals:
        if r["arm"] in ("raw","A4","A16"):
            print(r["sign"],r["region"],r["backbone"],r["arm"],round(r["w2"],5))


if __name__=="__main__":
    main()
