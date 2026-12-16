#!/usr/bin/env bash
# Invoked from the pinned Git object over SSH. Do not touch the active P5 checkout.
set -euo pipefail
cd /root/ks-work/KS-two-step-diffusion
rev=${1:?required Git revision}
stage=${2:-followup}
case "$stage" in
    followup|moments|confirm|overnight|round2|round3|round4|round5|round6) ;;
    *) exit 2 ;;
esac
[[ "$rev" =~ ^[0-9a-f]{40}$ ]]
[[ "$(git rev-parse "$rev^{commit}")" = "$rev" ]]
base=results/fullscale
out=$base/sensitivity_experiment
test -d "$out"
exec 7>"$base/.followup.lock"
if ! flock -n 7; then
    echo "KS_BUSY: continuation already registered, no second submission"
    exit 0
fi
log=$(mktemp "$out/continue-${rev:0:10}-XXXXXXXX.log")
nohup bash -c '
    set -euo pipefail
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1
    rev=$1
    stage=$2
    py=/opt/conda/bin/python
    base=results/fullscale
    echo "KS_WAIT: queued $stage $rev; waiting for exclusive access"
    exec 9>"$base/.research-wave.lock"
    flock 9
    echo "KS_LOCKED: previous wave released the GPU lock"
    test "$(git branch --show-current)" = research/paper-floor-and-design
    git merge --ff-only "$rev"
    test "$(git rev-parse HEAD)" = "$rev"
    git -c core.filemode=false diff --exit-code --stat HEAD -- fullscale scripts \
        results/fullscale/extrapolation/summary_s88.json
    echo "KS_SYNCED: $rev"
    "$py" -m unittest -v scripts.test_cloud_followup
    if [[ "$stage" == round2 || "$stage" == round3 || "$stage" == round4 || "$stage" == round5 || "$stage" == round6 ]]; then
        "$py" -m unittest -v scripts.test_round2
    fi
    if [[ "$stage" == round3 ]]; then
        "$py" -m unittest -v scripts.test_round3
    fi
    if [[ "$stage" == round4 || "$stage" == round5 || "$stage" == round6 ]]; then
        "$py" -m unittest -v scripts.test_round3 scripts.test_round4
    fi
    if [[ "$stage" == round5 || "$stage" == round6 ]]; then
        "$py" -m unittest -v scripts.test_round5
    fi
    if [[ "$stage" == round6 ]]; then
        "$py" -m unittest -v scripts.test_jcp_math scripts.test_round6
    fi
    "$py" -u "scripts/cloud_${stage}.py" --execute
    echo "KS_COMPLETE: $stage analysis saved"
' -- "$rev" "$stage" >"$log" 2>&1 </dev/null 7>&7 &
pid=$!
exec 7>&-
echo "KS_QUEUED: PID=$pid log=$log"
tail -n +1 --pid="$pid" -f "$log" | /opt/conda/bin/python -u -c '
import sys, re
for line in sys.stdin:
    step = re.search(r"step (\d+)/1440000 loss=", line)
    if step and int(step[1]) != 1000 and int(step[1]) % 20000:
        continue
    if "  loaded s" not in line:
        print(line, end="")
'
wait "$pid"
