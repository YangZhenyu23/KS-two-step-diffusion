"""Ship the committed first wave via interactive OpenSSH (SCP, then SSH).

Run from a terminal with `python scripts/launch_research.py --launch`.
The local process only packages code and frozen checkpoints. OpenSSH handles
host verification and authentication; no password is read by this program.
"""
import argparse
import base64
import hashlib
import os
import shlex
import subprocess
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "root@xj-member.bitahub.com"
OPTIONS = ["-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15"]
BRANCH = "research/paper-floor-and-design"
REPOSITORY = "YangZhenyu23/KS-two-step-diffusion"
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


def live_command(revision, p5=False):
    """Fast-forward the existing cloud checkout, with no duplicate worktree."""
    runtime = shlex.join([*FILES, "scripts/cloud_live.py", "scripts/cloud_shape.py",
                          "scripts/review_wave.py"])
    return f"""set -eu
export GIT_TERMINAL_PROMPT=0
root="$HOME/ks-work/KS-two-step-diffusion"
repo=https://github.com/{REPOSITORY}.git
mkdir -p "$HOME/ks-work"
exec 8>"$HOME/ks-work/.ks-sync.lock"
flock -n 8 || {{ echo 'KS_BUSY: sync in progress'; exit 1; }}
if [ ! -e "$root" ]; then
    git clone --single-branch --branch {BRANCH} "$repo" "$root"
fi
cd "$root"
test -d .git || {{ echo 'KS_STOP: existing non-Git directory, preserved'; exit 1; }}
test -x /opt/conda/bin/python || {{ echo 'KS_STOP: Ubuntu Python missing'; exit 1; }}
exec 9>results/fullscale/.research-wave.lock
if flock -n 9; then
    if [ "$(git rev-parse HEAD)" != {revision} ]; then
        test "$(git branch --show-current)" = {BRANCH} || {{
            echo 'KS_STOP: wrong branch, checkout preserved'; exit 1;
        }}
        git fetch --no-tags "$repo" {BRANCH}
        test "$(git rev-parse FETCH_HEAD)" = {revision} || {{
            echo 'KS_STOP: GitHub changed during sync'; exit 1;
        }}
        git merge --ff-only {revision}
    fi
    test "$(git rev-parse HEAD)" = {revision} || {{ echo 'KS_STOP: unexpected revision'; exit 1; }}
    echo "KS_SYNCED: $(git rev-parse HEAD)"
    /opt/conda/bin/python -c 'import json, pathlib, subprocess
p="results/fullscale/sensitivity_experiment/designs.json"
def lhs(data):
    return [(v["i"], v["j"]) for v in json.loads(data)["designs"]["lhs"]["points"]]
if lhs(subprocess.check_output(["git", "show", "HEAD:"+p])) != lhs(pathlib.Path(p).read_bytes()):
    raise SystemExit("KS_STOP: cloud LHS differs from GitHub")'
    if ! git -c core.filemode=false diff --quiet HEAD -- {runtime}; then
        echo 'KS_ISOLATED: preserving cloud edits; extracting only committed runtime files'
        git -c core.filemode=false diff --name-only HEAD -- {runtime}
        run=$(mktemp -d "/tmp/ks-{revision[:12]}-XXXXXXXX")
        git archive --format=tar -o "$run/runtime.tar" HEAD -- {runtime}
        cd "$run"
        tar -xf runtime.tar
        base="$root/results/fullscale"
        mkdir -p "$base/transport_s88"
        ln -s "$base/data" results/fullscale/data
        ln -s "$base/sensitivity_experiment" results/fullscale/sensitivity_experiment
        ln -s "$base/transport_s88" results/fullscale/transport_s88
        ln -s "$base/.research-wave.lock" results/fullscale/.research-wave.lock
    fi
    /opt/conda/bin/python -u scripts/cloud_live.py --start {"--p5" if p5 else ""}
else
    echo 'KS_BUSY: existing wave; monitor only'
fi
exec 9>&-
exec 8>&-
exec /opt/conda/bin/python -u scripts/cloud_live.py --watch
"""


def followup_command(revision, moments=False, confirm=False, overnight=False, round2=False, round3=False,
                     round4=False, round5=False, round6=False):
    # Fetch into the object database, but leave the active checkout and worker
    # untouched. Only the pinned queue script runs before the GPU lock releases.
    stage = ("round6" if round6 else "round5" if round5 else "round4" if round4
             else "round3" if round3 else "round2" if round2
             else "overnight" if overnight else "confirm" if confirm
             else "moments" if moments else "followup")
    # Back up only prior metrics in the same authenticated session as the launch.
    archive = """
(
    set -o pipefail
    cd results/fullscale/sensitivity_experiment/p5_extrapolation_v1/round2_v1
    test -s round2_finished.json
    printf 'KS_ARCHIVE: '
    tar -czf - -- *.json factorial36/detail.csv blind24/detail.csv grid155/detail.csv coupled8/detail.csv | base64 -w0
    echo
)
""" if round3 else ""
    if round5:
        archive = """
(
    set -o pipefail
    cd results/fullscale/sensitivity_experiment/p5_extrapolation_v1/round4_v1
    test -s round4_finished.json
    printf 'KS_ARCHIVE: '
    tar -czf - -- round4_finished.json plan.json pair_check.json detail.csv sign.csv references.csv summary.json | base64 -w0
    echo
)
"""
    return f"""set -eu
cd /root/ks-work/KS-two-step-diffusion
export GIT_TERMINAL_PROMPT=0
git fetch --no-tags https://github.com/{REPOSITORY}.git {BRANCH}
test "$(git rev-parse FETCH_HEAD)" = {revision}
{archive}
git show {revision}:scripts/queue_bitahub.sh | bash -s -- {revision} {stage}
"""


def live(revision, p5=False, followup=False, moments=False, confirm=False, overnight=False, round2=False, round3=False,
         round4=False, round5=False, round6=False):
    published = subprocess.check_output(
        ["gh", "api", f"repos/{REPOSITORY}/commits/{BRANCH}", "--jq", ".sha"],
        cwd=ROOT, text=True).strip()
    if revision != published:
        raise SystemExit("KS_STOP: local HEAD differs from GitHub; sync before launching")
    env = os.environ.copy()
    env.pop("SSH_ASKPASS", None)
    env["SSH_ASKPASS_REQUIRE"] = "never"
    print(f"GitHub {revision[:12]} | Ubuntu GPU | Ctrl+C disconnects the monitor only", flush=True)
    remote = (followup_command(revision, moments, confirm, overnight, round2, round3, round4, round5, round6)
              if (followup or moments or confirm or overnight or round2 or round3
                  or round4 or round5 or round6)
              else live_command(revision, p5))
    if round5:
        remote += """
cd results/fullscale/sensitivity_experiment/p5_extrapolation_v1/round5_v1
if test -s round5_finished.json; then
    set -o pipefail
    printf 'KS_RESULTS: '
    tar -czf - -- round5_finished.json plan.json training.json round4_audit.json \
        moments/{summary.json,detail.csv} information/{summary.json,detail.csv} \
        encoding/{summary.json,detail.csv} | base64 -w0
    echo
fi
"""
    if round6:
        remote += """
cd results/fullscale/sensitivity_experiment/p5_extrapolation_v1/round6_v1
if test -s round6_finished.json; then
    set -o pipefail
    printf 'KS_RESULTS: '
    tar -czf - -- round6_finished.json plan.json training_moments.csv canonical_projections.json \
        multifidelity/{summary.json,detail.csv} attractive/{summary.json,detail.csv,training.json} | base64 -w0
    echo
fi
"""
    command = ["ssh", "-T", *OPTIONS, "-o", "ServerAliveInterval=30",
               "-p", "42087", HOST, remote]
    # Only remote stdout is mirrored. SSH prompts stay on the interactive tty.
    monitor = Path(tempfile.gettempdir()) / ("ks-p5-live.log" if p5 else "ks-wave-live.log")
    if followup:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-followup.log"
    if moments:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-moments.log"
    if confirm:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-confirm.log"
    if overnight:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-overnight.log"
    if round2:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-round2.log"
    if round3:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-round3.log"
    if round4:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-round4.log"
    if round5:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-round5.log"
    if round6:
        monitor = Path(tempfile.gettempdir()) / "ks-bitahub-round6.log"
    print(f"Monitor: {monitor}", flush=True)
    with monitor.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace") as session:
            for line in session.stdout:
                if ((round3 or round5) and line.startswith("KS_ARCHIVE: ")) or (
                        (round5 or round6) and line.startswith("KS_RESULTS: ")):
                    raw = base64.b64decode(line.split(": ", 1)[1].strip(), validate=True)
                    sha = hashlib.sha256(raw).hexdigest()
                    number = (6 if round6 else 5) if line.startswith("KS_RESULTS: ") else (4 if round5 else 2)
                    dest = monitor.with_name(f"ks-round{number}-{sha[:12]}.tar.gz")
                    dest.write_bytes(raw)
                    line = f"KS_BACKUP: {dest} bytes={len(raw)} sha256={sha}\n"
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        if session.returncode:
            raise SystemExit(f"KS_SESSION_EXIT: {session.returncode}; check the last cloud status")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--launch", action="store_true", help="package and submit via SCP")
    action.add_argument("--live", action="store_true", help="sync existing Ubuntu checkout and watch")
    action.add_argument("--p5", action="store_true", help="sync, run only P5, and watch")
    action.add_argument("--followup", action="store_true", help="queue gated Bitahub follow-up behind P5")
    action.add_argument("--moments", action="store_true", help="queue post-P5 calibration and DP controls")
    action.add_argument("--confirm", action="store_true", help="simulate the 15 planned off-grid clouds and score the locked calibration")
    action.add_argument("--overnight", action="store_true", help="queue the overnight P8/P5-F/P7/P6 completion pipeline")
    action.add_argument("--round2", action="store_true", help="queue frozen-model ablations, coupled checks and 36 new cells")
    action.add_argument("--round3", action="store_true", help="archive round2 metrics and queue T1-T4 only")
    action.add_argument("--round4", action="store_true", help="signed-force check and 4/8/16-step paired sensitivity")
    action.add_argument("--round5", action="store_true", help="archive round4 and queue matched two-parameter controls")
    action.add_argument("--round6", action="store_true", help="queue 16-step training-moment refit, canonical projections and attractive-KS control")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if args.round6:
        return live(revision, round6=True)
    if args.round5:
        return live(revision, round5=True)
    if args.round4:
        return live(revision, round4=True)
    if args.round3:
        return live(revision, round3=True)
    if args.live or args.p5 or args.followup or args.moments or args.confirm or args.overnight or args.round2:
        return live(revision, args.p5, args.followup, args.moments, args.confirm, args.overnight, args.round2)
    archive = subprocess.check_output(["git", "archive", "--format=tar", revision, "--", *FILES],
                                      cwd=ROOT)
    print(f"HEAD {revision}: {len(archive)} bytes; launch={args.launch}", flush=True)
    if args.launch:
        launch(revision, archive)


if __name__ == "__main__":
    main()
