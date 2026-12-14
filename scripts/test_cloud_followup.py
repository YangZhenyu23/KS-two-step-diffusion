"""Bitahub preflight tests. No parameter updates or real particle data."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cloud_followup as run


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


if __name__ == "__main__":
    unittest.main()
