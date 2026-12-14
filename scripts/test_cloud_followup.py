"""Bitahub preflight tests. No parameter updates or real particle data."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cloud_confirm as confirm
from scripts import cloud_followup as run
from scripts import cloud_moments as moments
from scripts import cloud_overnight as overnight
from scripts.launch_research import followup_command


def pilot(shape=.23, calibrated=.29, inside=.09, radius=.02, unit=.13):
    def arm(w, i=.09, r=.05, h=.21):
        return {run.MU: {"mean": {"w2": w}, "radius_rmse": r, "unit_shape_w2": h},
                run.INSIDE: {"mean": {"w2": i}}}
    return {"direct": arm(.35), "calibrated": arm(calibrated),
            "shape": arm(shape, inside, radius, unit)}


class Decisions(unittest.TestCase):
    def test_pilot(self):
        self.assertEqual(run.decide([pilot()])["next"], "paired_89_90")
        for trial in (pilot(calibrated=.22), pilot(inside=.095), pilot(unit=.21)):
            self.assertEqual(run.decide([trial])["next"], "covariance_diagnostic")

    def test_paired(self):
        self.assertEqual(run.decide([pilot()] * 3)["next"], "paired_dp")
        self.assertEqual(run.decide([pilot(radius=.08)] * 3)["next"], "covariance_diagnostic")
        noisy = [pilot(shape=s) for s in (.11, .21, .52)]
        self.assertFalse(run.decide(noisy)["checks"]["two_se"])
        with self.assertRaises(ValueError):
            run.decide(noisy[:2])

    def test_covariance(self):
        cov = np.array([[2., .25], [.25, 1.]])
        inv = run.matrix_power(cov, -.5)
        np.testing.assert_allclose(inv @ cov @ inv, np.eye(2), atol=1e-10)
        with self.assertRaises(ValueError):
            run.matrix_power(np.zeros((3, 3)), -.5)

    def test_no_leak(self):
        report = {"complete": True, "seed": 88, "training": [], "models": {}}
        with patch.object(run.p5.queue, "read", return_value=report):
            with self.assertRaises(ValueError):
                run.checked(run.OUT, 89, [], {}, run.ARMS)


class Moments(unittest.TestCase):
    def test_calibration(self):
        trial = pilot(calibrated=.25)
        for arm in trial.values():
            for zone in ("sigma_extrap", "corner"):
                arm[zone] = arm[run.MU]
        self.assertTrue(moments.calibration_check([trial] * 3)["passed"])
        with self.assertRaises(ValueError):
            moments.calibration_check([trial])
        trial["calibrated"][run.MU]["radius_rmse"] = .06
        self.assertFalse(moments.calibration_check([trial] * 3)["passed"])
        trial["calibrated"][run.MU]["radius_rmse"] = .02
        trial["calibrated"][run.MU]["mean"]["w2"] = .29
        self.assertFalse(moments.calibration_check([trial] * 3)["passed"])

    def test_dp_controls(self):
        trial = pilot(calibrated=.25, shape=.22)
        trial["calibrated_two"] = trial["shape"]
        trial["dp_then_calibrated"] = pilot(shape=.23)["shape"]
        self.assertFalse(moments.promote_dp(trial))
        trial["dp_then_calibrated"] = pilot(shape=.20)["shape"]
        self.assertTrue(moments.promote_dp(trial))
        trial["dp_then_calibrated"] = pilot(shape=.20, inside=.10)["shape"]
        self.assertFalse(moments.promote_dp(trial))

    def test_launcher(self):
        rev = "a" * 40
        self.assertTrue(followup_command(rev).strip().endswith(rev + " followup"))
        self.assertTrue(followup_command(rev, moments=True).strip().endswith(rev + " moments"))
        self.assertTrue(followup_command(rev, confirm=True).strip().endswith(rev + " confirm"))
        self.assertTrue(followup_command(rev, overnight=True).strip().endswith(rev + " overnight"))


class Confirm(unittest.TestCase):
    def test_design(self):
        rows = confirm.probes()
        self.assertEqual(sum(row["new"] for row in rows), 15)
        self.assertEqual(sum(row["region"] == "mu_continuation" for row in rows), 9)
        self.assertEqual(sum(row["region"] == "corner" for row in rows), 6)
        old = {88 + 1009 * (i * 10 + j) for i in range(20) for j in range(10)}
        self.assertTrue(set(confirm.noise_seed(i) for i in range(15)).isdisjoint(old))

    def test_gate(self):
        passed = confirm.gate([.22, .21, .23], [.30, .31, .29])
        self.assertTrue(passed["passed_confirm"])
        self.assertGreaterEqual(passed["gain"], .20)
        short = confirm.gate([.27, .27, .27], [.30, .30, .30])
        self.assertFalse(short["passed_confirm"])
        self.assertTrue(short["passed"])


class Overnight(unittest.TestCase):
    def test_designs_and_digest(self):
        blind = overnight.blind_design()
        self.assertEqual(len(blind), 24)
        self.assertEqual(sum(r["representative"] for r in blind), 8)
        self.assertEqual(len(overnight.boundary_design()), 16)
        self.assertEqual(len(overnight.transfer_design()), 8)
        self.assertEqual(len(overnight.manifest_digest()), 64)
        all_init = [s for r in blind for s in r["init_seeds"]]
        self.assertEqual(len(all_init), len(set(all_init)))

    def test_coupled_integrator_matches_upstream(self):
        import sys
        from pathlib import Path
        import torch
        root = Path(__file__).resolve().parents[1]
        up = str(root / "upstream" / "MF-DeepParticle" / "deepparticle")
        if up not in sys.path:
            sys.path.insert(0, up)
        from training.protocol import simulate_original

        rng = np.random.default_rng(123)
        init = rng.normal(size=(20, 3)).astype(np.float64) * 0.5
        np.random.seed(999)
        ref = simulate_original(torch.from_numpy(init), 80.0, mu=2.5, dt=0.005, chunk=8, device="cpu").numpy().astype(np.float32)
        np.random.seed(999)
        noises = [np.random.normal(size=(20, 3)) for _ in range(4)]
        got = overnight.simulate_with_noise(init, 80.0, 2.5, noises, dt=0.005, chunk=8, device="cpu")
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
