"""Ship the committed first wave via interactive OpenSSH (SCP, then SSH).

Run from a terminal with `python scripts/launch_research.py --launch`.
The local process only packages code and frozen checkpoints. OpenSSH handles
host verification and authentication; no password is read by this program.
"""
import argparse
import os
import shlex
import subprocess
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "root@xj-member.bitahub.com"
OPTIONS = ["-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15"]
FILES = [
    "fullscale", "scripts/cloud_conditioning.py", "scripts/sensitivity_experiment.py",
    "scripts/sample_efficiency.py", "scripts/dp_two_param.py", "scripts/dp_refine.py",
    "scripts/decompose_transport.py", "results/fullscale/extrapolation/summary_s88.json",
    "results/fullscale/extrapolation/mf_s88/mf_two_param.pt",
    "results/fullscale/extrapolation/dp_s88/dp_corrector.pt",
]


def remote_command(revision, archive):
    # Keep each release independent, sharing only cloud data and completed runs.
    job = """
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/opt/conda/bin/python
"$py" -u scripts/cloud_conditioning.py --through physical_zscore --execute
out="$HOME/ks-work/KS-two-step-diffusion/results/fullscale/transport_s88"
if [ ! -s "$out/summary.json" ]; then
    "$py" -u scripts/decompose_transport.py --out "$out"
fi
echo 'First wave complete'
"""
    verify = """
import os, pathlib, re, sys, time
pid = int(sys.argv[1])
log = pathlib.Path("wave.log")
for _ in range(120):
    text = log.read_text(errors="replace") if log.is_file() else ""
    if "First wave complete" in text:
        print("KS_COMPLETE: all stages finished")
        sys.exit(0)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print("KS_FAILED: job exited before verified progress; check GPU, lock and preflight")
        print(*text.splitlines()[-14:], sep=chr(10))
        sys.exit(1)
    steps = re.findall(r"step (\\d+)/(\\d+) loss=", text)
    probe = re.findall(r"probe: ([0-9.]+) ms/update", text)
    if steps and probe and int(steps[-1][0]) >= 1000:
        print("KS_RUNNING: PID=%d step=%s/%s ms/update=%s" %
              (pid, *steps[-1], probe[-1]))
        sys.exit(0)
    time.sleep(1)
print("KS_UNCONFIRMED: no verified training step yet; do not submit again")
print(*text.splitlines()[-8:], sep=chr(10))
sys.exit(2)
"""
    return f"""set -eu
base="$HOME/ks-work/KS-two-step-diffusion/results/fullscale"
test -x /opt/conda/bin/python || {{ echo 'Missing cloud Python'; exit 1; }}
test -d "$base/data/full/clouds" || {{ echo 'Missing cloud data'; exit 1; }}
test -s "$base/sensitivity_experiment/normalization_verdict.json" || {{
    echo 'Previous normalization is incomplete or missing. No new job started.' >&2
    exit 1
}}
release=$(mktemp -d "$HOME/ks-work/wave-{revision[:12]}-XXXXXXXX")
cd "$release"
tar -xf {shlex.quote(archive)}
ln -s "$base/data" results/fullscale/data
ln -s "$base/sensitivity_experiment" results/fullscale/sensitivity_experiment
echo "Revision {revision}; release: $release"
echo "Previous normalization verdict:"
/opt/conda/bin/python -m json.tool "$base/sensitivity_experiment/normalization_verdict.json"
nohup flock -n "$base/.research-wave.lock" sh -c {shlex.quote(job)} >wave.log 2>&1 </dev/null &
pid=$!
echo "KS_PENDING: log=$release/wave.log"
/opt/conda/bin/python -u -c {shlex.quote(verify)} "$pid"
"""


def launch(revision, archive):
    # Native clients must inherit the interactive console, not a tar pipe or
    # a defunct IDE askpass helper. Credentials never pass through Python.
    env = os.environ.copy()
    env.pop("SSH_ASKPASS", None)
    env["SSH_ASKPASS_REQUIRE"] = "never"
    remote = f"/root/ks-work/wave-{revision[:12]}-{uuid.uuid4().hex}.tar"
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "wave.tar"
        package.write_bytes(archive)
        print("1/2 Upload via SCP (enter password if prompted)", flush=True)
        upload = subprocess.run(["scp", *OPTIONS, "-P", "42087", str(package),
                                 f"{HOST}:{remote}"], env=env)
        if upload.returncode:
            raise SystemExit(f"KS_UPLOAD_FAILED: SCP exit {upload.returncode}; no launch attempted")
    print("2/2 Start via SSH (enter password again if prompted)", flush=True)
    result = subprocess.run(["ssh", "-T", *OPTIONS, "-p", "42087", HOST,
                             remote_command(revision, remote)], env=env)
    if result.returncode:
        raise SystemExit(f"KS_NOT_VERIFIED: SSH exit {result.returncode}; inspect output above")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true", help="send to the rented host and submit")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=tar", revision, "--", *FILES],
                                      cwd=ROOT)
    print(f"HEAD {revision}: {len(archive)} bytes; launch={args.launch}", flush=True)
    if args.launch:
        launch(revision, archive)


if __name__ == "__main__":
    main()
