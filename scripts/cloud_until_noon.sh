#!/bin/bash
# Runs on the rented 4090. Waits for the MeanFlow queue, then finishes the
# registered comparison before 2026-12-14 12:00 Asia/Shanghai.
cd /root/ks-work/KS-two-step-diffusion
exec /opt/conda/bin/python -u scripts/cloud_until_noon.py
