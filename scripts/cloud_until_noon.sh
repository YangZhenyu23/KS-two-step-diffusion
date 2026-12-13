#!/bin/bash
# Runs on the rented 4090. Does not start until the MeanFlow queue exits,
# then keeps going until 2026-12-15 12:00 Asia/Shanghai.
cd /root/ks-work/KS-two-step-diffusion
exec /opt/conda/bin/python -u scripts/cloud_until_noon.py
