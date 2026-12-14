"""Exploratory P6: does DP improve shape after the same physical moment calibration?"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cloud_followup as run
from scripts import cloud_shape as p5

SEEDS = (88, 89, 90)
ZONES = (run.MU, run.INSIDE, "sigma_extrap", "corner")


def compare(reports, candidate, control):
    if len(reports) != 3:
        raise ValueError("three paired seeds required")
    results = {}
    for zone in ZONES:
        a = [run.metric(report, candidate, zone) for report in reports]
        b = [run.metric(report, control, zone) for report in reports]
        if any(v <= 0 or not math.isfinite(v) for v in a + b):
            raise ValueError(f"invalid W2 in {zone}")
        result = p5.queue.compare(a, b)
        result.update(gain=1 - sum(a)/sum(b), wins=sum(x < y for x, y in zip(a, b)))
        results[zone] = result
    return results


def eligible(results):
    return (results[run.MU]["passed"] and
            results[run.INSIDE]["candidate"] <= 1.05 * results[run.INSIDE]["baseline"])


def calibration_check(reports):
    stats = compare(reports, "calibrated", "direct")
    radius = {arm: sum(run.metric(s, arm, run.MU, "radius_rmse") for s in reports) / 3
              for arm in ("direct", "calibrated")}
    passed = (eligible(stats) and stats[run.MU]["candidate"] <= .8 * stats[run.MU]["baseline"]
              and radius["calibrated"] <= radius["direct"])
    return {"comparisons": stats, "mu_radius_rmse": radius, "passed": passed}


def promote_dp(stats):
    def w(arm, region=run.MU):
        return run.metric(stats, arm, region)
    return (w("dp_then_calibrated") < min(w("calibrated"), w("calibrated_two"))
            and w("dp_then_calibrated", run.INSIDE) <= 1.05 * w("calibrated", run.INSIDE))


def main():
    import fcntl
    lock = p5.queue.exp.OUT.parent / ".research-wave.lock"
    if not os.path.samestat(os.fstat(9), lock.stat()):
        raise RuntimeError("expected Bitahub exclusive queue lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run.OUT / "moments_finished.json").is_file():
        print("KS_SKIP: already finished", p5.queue.read(run.OUT / "moments_finished.json"))
        return
    if not (run.OUT / "finished.json").is_file() or not (run.OUT / "covariance88/summary.json").is_file():
        raise ValueError("previous P5 wave or covariance pilot incomplete")
    cells, regions = p5.manifest()
    # This stage must never silently retrain MF, even after an interrupted transfer.
    for seed in SEEDS:
        for arm in ("direct", "shape"):
            folder = p5.OUT / arm / f"seed{seed}"
            for filename in ("mf_two_param.pt", "training_log.json"):
                if not (folder / filename).is_file():
                    raise FileNotFoundError(folder / filename)
    reports = [run.checked(p5.OUT if seed == 88 else run.OUT / f"seed{seed}",
                           seed, cells, regions, run.ARMS) for seed in SEEDS]
    if run.decide(reports)["next"] != "covariance_diagnostic":
        raise ValueError("unexpected P5 decision")
    calibration = calibration_check(reports)
    run.record("moments_p5", calibration)
    run.record("moments_vs_shape", compare(reports, "calibrated", "shape"))
    p5.queue.preflight()
    # Reuse the seed-88 four-arm grid; create exactly two missing four-arm reports.
    cov = [run.covariance_diagnostic(cells, regions, seed) for seed in SEEDS]
    cov_vs_scale = compare(cov, "covariance", "calibrated")
    run.record("moments_covariance", cov_vs_scale)
    cross_grid = calibration_check(cov)
    run.record("moments_four_arm", cross_grid)
    # Do not substitute the covariant transform for the scalar primary arm after
    # seeing the scores. These exploratory comparisons use their own common grid.
    if not calibration["passed"] or not cross_grid["passed"]:
        run.record("moments_finished", {"reason": "calibration failed the cross-grid guard"})
        return
    dp = [run.dp_pair(cells, regions, 88, calibration_study=True)]
    if not promote_dp(dp[0]):
        run.record("moments_finished", {"reason": "DP pilot failed; no extra DP fits",
                                        "covariance_pass": eligible(cov_vs_scale)})
        return
    for seed in SEEDS[1:]:
        dp.append(run.dp_pair(cells, regions, seed, calibration_study=True))
    vs_one = compare(dp, "dp_then_calibrated", "calibrated")
    vs_two = compare(dp, "dp_then_calibrated", "calibrated_two")
    run.record("moments_finished", {
        "dp_then_calibrated_vs_calibrated": vs_one,
        "dp_then_calibrated_vs_two": vs_two,
        "direct_dp_vs_direct": compare(dp, "direct_dp", "direct"),
        "dp_pass": eligible(vs_one) and eligible(vs_two),
        "covariance_pass": eligible(cov_vs_scale)})


if __name__ == "__main__":
    if sys.platform != "linux" or sys.argv[1:] != ["--execute"]:
        raise SystemExit("Use the Bitahub queue with --moments")
    main()
