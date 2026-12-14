"""Ubuntu side of launch_research.py --live. Only the watcher is tied to SSH."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/fullscale/sensitivity_experiment"
LOG = OUT / "live-wave.log"
LOCK = OUT.parent / ".research-wave.lock"


def wave(p5=False):
    os.chdir(ROOT)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        if p5:
            subprocess.run([sys.executable, "-u", "scripts/cloud_shape.py", "--execute"], check=True)
        else:
            subprocess.run([sys.executable, "-u", "scripts/cloud_conditioning.py", "--execute",
                            "--through", "physical_zscore"], check=True)
            out = OUT.parent / "transport_s88"
            if not (out / "summary.json").is_file():
                print("KS_DIAGNOSTICS: MF and MF+DP, 200 parameter cells", flush=True)
                subprocess.run([sys.executable, "-u", "scripts/decompose_transport.py",
                                "--out", str(out)], check=True)
    except subprocess.CalledProcessError as exc:
        print(f"KS_FAILED: {exc.cmd[2]} exit {exc.returncode}", flush=True)
        return 1
    print("KS_COMPLETE: P5 finished" if p5 else "KS_COMPLETE: first wave finished", flush=True)
    return 0


def start(p5=False):
    import fcntl
    # Keep the exact flock acquired by the sync shell across fork/exec. Neither
    # the watcher nor its SSH connection owns the lock after startup.
    if not os.path.samestat(os.fstat(9), LOCK.stat()):
        raise RuntimeError("expected the Ubuntu wave lock on descriptor 9")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if LOG.exists():
        LOG.rename(OUT / f"live-wave-{time.time_ns()}.log")
    with LOG.open("x", encoding="utf-8") as log:
        cmd = [sys.executable, "-u", __file__, "--worker"]
        if p5:
            cmd.append("--p5")
        job = subprocess.Popen(cmd, cwd=ROOT,
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, pass_fds=(9,))
    print(f"KS_PENDING: PID={job.pid}, log={LOG}", flush=True)


def watch():
    import fcntl
    if not LOG.is_file():
        raise SystemExit("KS_NO_LOG: no live wave in this checkout")
    probe = None
    last = 0
    with LOG.open(encoding="utf-8", errors="replace") as stream, LOCK.open("a") as lock:
        while True:
            line = stream.readline()
            if not line:
                try:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(1)
                    continue
                line = stream.readline()
                if not line:
                    raise SystemExit("KS_STOP: worker ended without a completion marker")
            if "KS_ARM:" in line or "KS_DIAGNOSTICS:" in line:
                probe, last = None, 0
            timed = re.search(r"probe: ([0-9.]+) ms/update", line)
            if timed:
                probe = float(timed[1])
            step = re.search(r"step (\d+)/(\d+) loss=([^\s]+)", line)
            if step:
                done, total = int(step[1]), int(step[2])
                if probe and done >= 1000 and (not last or done-last >= 20000 or done == total):
                    eta = (total-done) * probe / 60000
                    print(f"KS_RUNNING: {done}/{total} ({done/total:.1%}) loss={step[3]} "
                          f"{probe:.3f} ms/update ETA={eta:.1f} min", flush=True)
                    last = done
                continue
            if "  loaded s" in line or ": W2=" in line:
                continue
            print(line.rstrip(), flush=True)
            if line.startswith("KS_COMPLETE:"):
                return 0
            if line.startswith("KS_FAILED:"):
                return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--start", action="store_true")
    action.add_argument("--watch", action="store_true")
    action.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--p5", action="store_true", help="run only the P5 pilot")
    args = parser.parse_args()
    if sys.platform != "linux":
        raise SystemExit("Ubuntu only; use launch_research.py --live on the client")
    sys.exit(start(args.p5) if args.start else watch() if args.watch else wave(args.p5))
