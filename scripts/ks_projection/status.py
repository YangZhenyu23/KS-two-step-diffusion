"""Read-only KS/JCP handoff status. No Torch initialization, launch, writes or polling."""
from datetime import datetime
from pathlib import Path
import argparse
import sys

BASE = Path(__file__).resolve().parents[2]
FP = BASE/"results/fullscale/force_projection"
JOBS = [
    ("panel refs","panelrefs1","panel_v1/refs_done.json",216,["panel_v1/clouds/v*.json"]),
    ("score","panelscore1","panel_v1/scores_done.json",216,["panel_v1/scores/v*.json"]),
    ("mesh_panel","meshtest1","panel_v1/mesh_done.json",208,["panel_v1/mesh/v*.json"]),
    ("bridge","bridge1","bridge_v1/clouds_done.json",192,["bridge_v1/*/p*_*.json"]),
    ("bridge_score 3","bridgeot1","bridge_v1/scores_done.json",432,["bridge_v1/scores/*/p*_d*.json"]),
    ("full_transport","matching1","matching_v1/done.json",288,["matching_v1/panel/v*.json","matching_v1/archive/*_p*.json"]),
    ("refinement","refine1","refinement_v1/done.json",52,["refinement_v1/t*_*.json"]),
]
AUDITS = ["panel","bridge","matching","refinement"]


def processes():
    try:
        import psutil
    except ImportError:
        return None
    found = {}
    for p in psutil.process_iter(["name","cmdline","pid","ppid"]):
        if not (p.info["name"] or "").lower().startswith("python"):
            continue
        command = p.info.get("cmdline") or []
        if "-m" not in command:
            continue
        j = command.index("-m")+1
        if j>=len(command) or not command[j].startswith("scripts.ks_projection."):
            continue
        try:
            if Path(p.cwd()).resolve()!=BASE:
                continue
        except (psutil.Error,OSError):
            continue
        name = " ".join(command[j:]).split("scripts.ks_projection.",1)[1]
        found.setdefault(name,{})[p.info["pid"]] = p.info["ppid"]
    return {name:[pid for pid,parent in records.items() if parent not in records]
            for name,records in found.items()}


def last_line(file):
    if not file.is_file():
        return ""
    with file.open("rb") as handle:
        handle.seek(max(0,file.stat().st_size-8192))
        lines = handle.read().decode("utf-8","replace").strip().splitlines()
    return lines[-1][:140] if lines else ""


def run(detail=False):
    procs = processes()
    print(datetime.now().astimezone().isoformat(timespec="seconds")," marker counts; done != audited")
    for method,stem,marker,size,patterns in JOBS:
        count = sum(1 for pat in patterns for _ in FP.glob(pat))
        done = (FP/marker).is_file()
        ids = (procs or {}).pop(method,[])
        error = last_line(FP/(stem+".err.log"))
        state = ("DONE" if count==size else "CHECK") if done else (
             "DUPLICATE" if len(ids)>1 else "RUN" if ids else "UNKNOWN" if procs is None else "CHECK")
        print(f"{method:19} {count:4}/{size:<4} {state}",(",".join(map(str,ids)) if ids else ""),
              "log!" if error else "")
        if detail:
            print(" ",stem,last_line(FP/(stem+".log")))
            if error:
                print(" ",error)
    for name,ids in (procs or {}).items():
        if name.split()[0]!="status":
            print("additional",name,",".join(map(str,ids)))
    audits = [k for k in AUDITS if (FP/"tables"/(k+"_audit.json")).is_file()]
    print("audit files",", ".join(audits) or "none")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detail",action="store_true")
    run(parser.parse_args().detail)
