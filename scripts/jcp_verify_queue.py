"""Local single-GPU queue. Requires a completed generation manifest and a frozen plan."""
from pathlib import Path
import os
import time
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.jcp_verify_refs import OUT, ROOT, log, read, sha
D = OUT.parent/"response_validation_v1"


def execute(name,*args):
    log("BEGIN",name,*args)
    code = subprocess.call([sys.executable,"-B","-u",str(ROOT/"scripts"/(name+".py")),*args],
                           cwd=ROOT,creationflags=(subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0))
    log("END",name,"code",code)
    return code


def main():
    ph = sha(OUT/"protocol.json")
    assert read(D/"protocol.json")["parent"]==ph
    log("QUEUED",ph,sha(D/"protocol.json"))
    while not (OUT/"refs_done.json").exists():
        time.sleep(15)
    assert read(OUT/"refs_done.json")["protocol"]==ph
    failures = []
    for marker,name,args in [(OUT/"timing.json","jcp_verify_timing",()),
                             (D/"done.json","jcp_response_blind",("run",)),
                             (D/"timing.json","jcp_response_timing",())]:
        if not marker.exists() and execute(name,*args)!=0:
            failures.append(name)
    if failures:
        raise RuntimeError(f"Check stages {failures}")
    log("QUEUE FINISHED")


if __name__=="__main__":
    if os.name=="nt":
        import ctypes,msvcrt
        lock = (D/"queue.tmp").open("a+b")
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            lock.close()
