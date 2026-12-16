"""Small CPU checks for the signed-force and three-step round. No GPU, no training."""
import math
import unittest

import numpy as np

from scripts import cloud_round4 as r
from scripts.launch_research import followup_command

t, G, old = r.t, r.G, r.old


class Round4(unittest.TestCase):
    def test_signed_pair_force_matches_benchmark(self):
        rows = r.pair_check()
        by = {(x["distance"], x["sign"]): x["velocity"] for x in rows}
        self.assertLess(by[(G.DELTA/2, 1)], 0)       # near field approaches
        self.assertGreater(by[(2*G.DELTA, 1)], 0)    # far field separates
        self.assertAlmostEqual(by[(G.DELTA, 1)], 0)
        for d in (G.DELTA/2, 2*G.DELTA, 1.):
            self.assertAlmostEqual(by[(d, 1)], -by[(d, -1)])

    def test_nested_noise_preserves_increments(self):
        noise, half = t.split_noise((7, 3), 3000048, 5000012)
        quarter = r.quarter_noise(half, 7000012)
        self.assertEqual((len(noise), len(half), len(quarter)), (4, 8, 16))
        sixteen = np.array(quarter).reshape(4, 4, 7, 3).sum(1)/2
        np.testing.assert_allclose(sixteen, np.array(noise), atol=1e-13)

    def test_reference_stats_and_paired_scores(self):
        x0 = np.random.default_rng(4).normal(size=(30, 3)).astype(np.float32)
        sigma, mu = 40., 2.
        noise, half = t.split_noise(x0.shape, 3000002, 5000002)
        quarter_noise = r.quarter_noise(half, 7000002)
        refs = [old.simulate_with_noise(x0, sigma, mu, steps, dt=G.DT/k, device="cpu", chunk=8)
                for steps, k in ((noise, 1), (half, 2), (quarter_noise, 4))]
        walk = np.sum([z.mean(0) for z in noise], axis=0)*math.sqrt(2*mu*G.DT)
        raw = refs[0]+.05
        pred = dict(direct=raw, calibrated=raw*.9)
        edges = t.common_edges(refs, {0: pred})
        stats = r.reference_stats(x0, refs, edges, walk, sigma)
        self.assertTrue(all(np.isfinite(v) for v in stats.values()))
        # same expressions as score_pair; the cached coarse/fine scores must be accepted
        rng = np.random.default_rng(12)
        draws = [(rng.choice(30, 20, replace=False), rng.choice(30, 20, replace=False)) for _ in range(3)]
        past = {(label, n): t.oracle(ref[a], pred["direct"][b], pred["calibrated"][b])
                for label, ref in zip(r.LEVELS[:2], refs) for n, (a, b) in enumerate(draws)}
        meta = dict(key="x", sigma=sigma, mu=mu, region="corner", rep=0, seed=88)
        rows = r.score_seed(meta, refs, pred, edges, past, 12, m=20)
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(row["metric"] == "particle" for row in rows), 9)
        for row in rows:
            if row["metric"] == "particle":
                residual = (row["calibrated"]**2-row["optimal"]**2-row["center_sq"]
                            -(row["predicted_radius"]-row["optimal_radius"])**2)
                self.assertLess(abs(residual), 1e-7)
        bad = dict(past)
        bad[("coarse", 0)] = dict(past[("coarse", 0)], ref_radius=9.)
        with self.assertRaises(AssertionError):
            r.score_seed(meta, refs, pred, edges, bad, 12, m=20)

    def test_launch(self):
        rev = "2"*40
        self.assertTrue(followup_command(rev, round4=True).strip().endswith(rev+" round4"))
        self.assertNotIn("KS_ARCHIVE", followup_command(rev, round4=True))


if __name__ == "__main__":
    unittest.main()
