#!/bin/bash
# Wait until the MeanFlow queue exits, then score, train correctors, and
# run the scale-free follow-up. Safe to start while the queue is still running.
set -u
cd /root/ks-work/KS-two-step-diffusion
PY=/opt/conda/bin/python
while pgrep -f "sensitivity_experiment.py queue" >/dev/null; do
  sleep 60
done
git pull --ff-only origin research/paper-floor-and-design
$PY -u scripts/sensitivity_experiment.py finish --device cuda
$PY -u scripts/sensitivity_experiment.py posthoc --device cuda
echo PIPELINE_DONE
