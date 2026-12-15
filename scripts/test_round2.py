"""CPU-only checks; no cloud artifacts or training required."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cloud_round2 as run
from scripts.launch_research import followup_command
from scripts.round2_metrics import design, regional_test, summarize
from fullscale import scale_shape as ss
from fullscale.model import TwoParamMeanflow
from scripts.dp_two_param import TwoParamCorrector


class Round2(unittest.TestCase):
    def test_frozen_grid(self):
        self.assertEqual(run.digest(design()), "3e31fd3dd77630462028679058d32cfb89f9d2a2d7ec2d22e7552d57d0aa3a39")
        self.assertEqual(len({s for row in design() for s in row["initial"]+row["noise"]}), 144)
        rev = "1"*40
        self.assertTrue(followup_command(rev, round2=True).strip().endswith(rev+" round2"))

    def test_two_seed_levels(self):
        rows = [dict(p, seed=s, rep=r, model=a,
                     w2=1. if a == "direct" else (.6 if p["region"] == "sigma_extrap" else .9))
                for p in design() for s in run.old.SEEDS_5 for r in (0, 1)
                for a in ("direct", "calibrated")]
        result = regional_test(rows)
        self.assertTrue(result["supported"])
        self.assertAlmostEqual(result["paired_mean"], .3)
        for row in rows:
            if row["region"] == "corner" and row["rep"] == 1 and row["model"] == "calibrated":
                row["w2"] = .5
        self.assertFalse(regional_test(rows)["supported"])
        for incomplete in (rows[:-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                regional_test(incomplete)

    def test_tail_is_by_cell(self):
        rows = [dict(model="direct", region="corner", seed=88, key=i, w2=v,
                     center_sq=v*v, scale_sq=0., shape_sq=0., unit_shape_w2=0.)
                for i in range(11) for v in (0, 2*i)]
        data = summarize(rows)["direct"]["external"]["88"]
        self.assertAlmostEqual(data["w2"], 5)
        self.assertAlmostEqual(data["worst10"], 9.5)
        self.assertAlmostEqual(data["p90"], 9)

    def setUp(self):
        torch.manual_seed(8)
        self.cloud = torch.randn(48, 3)
        cells = run.G.full_grid()[:45]
        centers, radii = np.ones((45, 3)), np.full(45, 2.)
        self.spec = ss.fit(cells, centers, radii)
        self.plain = run.metrics.fit_plain(cells, centers, radii)

    def test_isolated_moments(self):
        p = run.ablate(self.cloud, self.spec, self.plain, 85., 1.15)
        self.assertEqual(self.plain.shape, (6, 4))
        u, c, r = ss.normalize(self.cloud[None])
        for arm, x in p.items():
            unit, center, radius = ss.normalize(torch.from_numpy(x)[None])
            torch.testing.assert_close(unit, u)
            torch.testing.assert_close(center, c if arm == "radius_only" else torch.ones_like(c))
            if arm == "center_only":
                torch.testing.assert_close(radius, r)
            if arm == "log_ridge":
                self.assertAlmostEqual(radius.item(), 2., places=5)

    @patch("builtins.print")
    def test_joint_scoring_and_resume(self, _print):
        mf = TwoParamMeanflow().eval()
        models = {s: (mf, {"dp": TwoParamCorrector().eval(), "unit": TwoParamCorrector().eval()}
                      if s in run.old.SEEDS_3 else {}) for s in run.old.SEEDS_5}
        bundle = models, self.spec, self.plain
        items = [(p, 0) for p in design() if p["key"] in ("r2_00", "r2_03", "r2_18", "r2_21")]
        def load(row, rep):
            return self.cloud.numpy(), {rep: self.cloud.numpy()+.1}
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)), ThreadPoolExecutor(1) as pool:
            rows = run.evaluate(pool, "tiny", items, load, bundle, "abc")
            self.assertEqual(len(rows), 4*(5*7+3*4))
            self.assertEqual(rows, run.evaluate(pool, "tiny", items, None, bundle, "abc"))
            with self.assertRaises(ValueError):
                run.evaluate(pool, "tiny", items, None, bundle, "xyz")
            checks = run.report("tiny_summary", rows)
            self.assertEqual(checks["calibrated_vs_direct"]["external"]["seeds"], ["88","89","90","91","92"])
            self.assertEqual(checks["unit_dp_renorm_vs_calibrated_two"]["all"]["seeds"], ["88","89","90"])
            exact = run.particle_scores
            with patch.object(run, "particle_scores", side_effect=lambda *args: exact(*args, m=24)):
                refs = {"coarse": self.cloud.numpy()+.1, "fine": self.cloud.numpy()+.2}
                paired = run.evaluate(pool, "paired", items, lambda *_: (self.cloud.numpy(), refs),
                                      bundle, "abc", coupled=True)
                contrasts = run.coupled_reports(paired)
                self.assertEqual(len(contrasts), 4)
                for comp in contrasts.values():
                    self.assertIn("calibrated_vs_log_ridge", comp)
                    self.assertIn("unit_dp_renorm_vs_calibrated_two", comp)

    def test_paired_reference_draws(self):
        preds = {name: self.cloud.numpy() for name in run.metrics.EXACT}
        result = run.particle_scores(self.cloud.numpy(), preds, 10, m=24)
        self.assertEqual(len(result["direct"]), 3)
        for values in result.values():
            self.assertEqual(values, result["direct"])

    def test_simulation_resume(self):
        from fullscale import generate
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)), \
                patch.object(run.G, "N_PARTICLES", 10), \
                patch.object(generate, "simulate", side_effect=lambda x, *args: x+.1) as sim, \
                patch("builtins.print"):
            run.simulate_new(design())
            run.simulate_new(design())
            self.assertEqual(sim.call_count, 72)
            self.assertEqual(len(run.read(Path(tmp)/"simulations.json")), 72)


if __name__ == "__main__":
    unittest.main()
