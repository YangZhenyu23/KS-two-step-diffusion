"""Ship the committed first wave over one interactive OpenSSH connection.

Run from a terminal with `python scripts/launch_research.py --launch`.
The local process only packages code and frozen checkpoints. OpenSSH handles
host verification and authentication; no password is read by this program.
"""
import argparse
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "fullscale", "scripts/cloud_conditioning.py", "scripts/sensitivity_experiment.py",
    "scripts/sample_efficiency.py", "scripts/dp_two_param.py", "scripts/dp_refine.py",
    "scripts/decompose_transport.py", "results/fullscale/extrapolation/summary_s88.json",
    "results/fullscale/extrapolation/mf_s88/mf_two_param.pt",
    "results/fullscale/extrapolation/dp_s88/dp_corrector.pt",
]


def remote_command(revision):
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
    return f"""set -eu
base="$HOME/ks-work/KS-two-step-diffusion/results/fullscale"
test -x /opt/conda/bin/python
test -d "$base/data/full/clouds"
test -s "$base/sensitivity_experiment/normalization_verdict.json" || {{
    echo 'Previous normalization is incomplete or missing. No new job started.' >&2
    exit 1
}}
release=$(mktemp -d "$HOME/ks-work/wave-{revision[:12]}-XXXXXXXX")
cd "$release"
tar -xf -
ln -s "$base/data" results/fullscale/data
ln -s "$base/sensitivity_experiment" results/fullscale/sensitivity_experiment
echo "Revision {revision}; release: $release"
echo "Previous normalization verdict:"
/opt/conda/bin/python -m json.tool "$base/sensitivity_experiment/normalization_verdict.json"
nohup flock -n "$base/.research-wave.lock" sh -c {shlex.quote(job)} >wave.log 2>&1 </dev/null &
echo "Submitted PID $!; check $release/wave.log for preflight, timing and completion."
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true", help="send to the rented host and submit")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=tar", revision, "--", *FILES],
                                      cwd=ROOT)
    print(f"HEAD {revision}: {len(archive)} bytes; launch={args.launch}", flush=True)
    if args.launch:
        subprocess.run(["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
                        "-p", "42087", "root@xj-member.bitahub.com", remote_command(revision)],
                       input=archive, check=True)


if __name__ == "__main__":
    main()
