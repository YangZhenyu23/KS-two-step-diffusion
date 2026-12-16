"""CPU-only checks of fifth-round encoding, data pairing and queue guards."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fullscale import model, scale_shape as ss, train
from scripts import cloud_round5 as r
from scripts.launch_research import followup_command


class Round5(unittest.TestCase):
    def test_mask_and_same_size_features(self):
        x = torch.randn(32, 3)
        blind = model.TwoParamMeanflow(conditioning="sigma_mask")
        sample = model.sample_two_param
        self.assertTrue(torch.equal(sample(blind, x, 185., .35), sample(blind, x, 185., 14.2)))
        self.assertFalse(torch.equal(sample(blind, x, 185., .35), sample(blind, x, 85., .35)))
        self.assertEqual(sum(p.numel() for p in blind.parameters()), 9027)
        s, m = torch.tensor([185.]).log10(), torch.tensor([8.3]).log10()
        a, b = [model.factor_columns(s, m, k) for k in model.FACTOR_MODES]
        ref, _ = ss.features(185., 8.3)
        np.testing.assert_allclose(torch.cat(b[2:]).numpy(), np.array(ref)[[1, 3, 4, 5]], rtol=1e-6)
        self.assertTrue(torch.equal(torch.cat(a[:4]), torch.cat(b[:4])))
        self.assertFalse(torch.equal(torch.cat(a[4:]), torch.cat(b[4:])))

    def test_checkpoint_and_jvp(self):
        x = torch.randn(12, 3)
        u = torch.zeros(12, 1)
        v = torch.ones_like(u)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("log10", "sigma_mask", *model.FACTOR_MODES):
                net = model.TwoParamMeanflow(conditioning=mode)
                self.assertEqual(net.net[0].in_features, 11 if mode in model.FACTOR_MODES else 7)
                out, deriv = torch.func.jvp(lambda z, a, b: net(z, a, b, v, u),
                                            (x, u, v), (x, u, v))
                (out-deriv.detach()).square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
                path = Path(tmp)/"mf.pt"
                train._save(path, net, [], r.G.Config(device="cpu"), 0, 88)
                restored, _ = train.load_two(path, "cpu")
                self.assertEqual(restored.conditioning, mode)
                for which in (net, restored):
                    y = model.sample_two_param(which, x, 10., 1.)
                    torch.testing.assert_close(y, x-out.detach())

    def test_frozen_protocol(self):
        root = r.G.RESULTS
        with patch.object(r.t, "OUT", root/"round3_v1"), patch.object(r.t.prev, "OUT", root/"round2_v1"):
            _, prev, _, _ = r.r4.inputs()
        self.assertEqual(len(set(prev["training"])), 45)
        self.assertEqual(len(prev["design"]), 36)
        self.assertEqual(r.STEPS, r.t.old.p5.STEPS)
        self.assertEqual(len(r.SEEDS), 3)

    def test_prior_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r.r4, "OUT", Path(tmp)):
            root = Path(tmp)
            for file in r.R4_FILES:
                r.write(root/file, {})
            draws = [dict(key=p["key"], region=p["region"], rep=j, seed=s, draw=n,
                          metric="particle", dt="quarter", direct=1.,
                          calibrated=(.7 if not j else 1.1) if p["region"] == "sigma_extrap" else 1.)
                     for p in r.t.metrics.design() if p["sigma"] > 150
                     for j in (0, 1) for s in r.SEEDS for n in range(3)]
            r.E.write_csv(root/"detail.csv", draws)
            scores = r.t.paired(draws)
            r.write(root/"summary.json", dict(paired={"quarter_particle":scores},
                                              reference={"corner":dict(cf_coupled_rms=2., fq_coupled_rms=1.,
                                                                      cf_center=.4, fq_center=.5)}))
            r.write(root/"round4_finished.json", dict(complete=True, protocol=r.digest({}),
                                                      files={f:r.sha(root/f) for f in r.R4_FILES}))
            logged = dict(protocol=r.digest({}), pooled=scores["pooled"])
            with patch.object(r.G, "RESULTS", root):
                r.write(root/"round4_v1/quarter_particle_pooled.json", logged)
                result = r.audit_round4()
                self.assertFalse(result["positive"])
                self.assertFalse(result["decreasing"]["corner"]["center"])
                r.E.write_csv(root/"detail.csv", draws[:-1])
                with self.assertRaises(ValueError):
                    r.quarter_scores(root/"detail.csv")
                with self.assertRaises(ValueError):
                    r.audit_round4()

    @patch("builtins.print")
    def test_controls_and_queue_resume(self, _):
        cells = [c for c in r.G.full_grid() if c.i < 15 and c.j in (0, 4, 8)]
        features, prior = zip(*(ss.features(c.sigma, c.mu) for c in cells))
        centers = np.array(features)[:, [4, 5, 1]]
        fits = r.ridge_controls(cells, centers, prior)
        for name, idx in (("no_cross", [4, 5]), ("linear_cross", [5]), ("quadratic_cross", [4])):
            self.assertFalse(np.any(np.array(fits[name]["coefficients"])[idx]))
        self.assertFalse(np.allclose(fits["no_cross"]["coefficients"][:4], fits["full"]["coefficients"][:4]))
        design = [r.t.metrics.design()[i] for i in (0, 3, 18, 21)]
        rng = np.random.default_rng(8)
        clouds = tuple(rng.normal(size=(24, 3)).astype(np.float32) for _ in range(2))
        with tempfile.TemporaryDirectory() as tmp, patch.object(r, "OUT", Path(tmp)), \
                patch.object(r.t, "cloud", return_value=clouds), ThreadPoolExecutor(1) as pool:
            for stage, arms in r.STAGES.items():
                names = ("log10",) if stage == "moments" else arms
                models = {seed:{k:model.TwoParamMeanflow(conditioning=k) for k in names} for seed in r.SEEDS}
                args = stage, design, models, fits, {}
                result = r.score_stage(*args, "tiny", pool)
                self.assertEqual(result, r.score_stage(*args, "tiny", pool))
                with self.assertRaises(ValueError):
                    r.score_stage(*args, "other", pool)
                json.dumps(result, allow_nan=False)

    def test_comparison(self):
        rows = [dict(seed=s, rep=j, model=k, w2=w, center_sq=1., radius_sq=4., region="corner")
                for s in r.SEEDS for j in (0, 1) for k, w in (("a", 2.), ("b", 1.))]
        self.assertTrue(r.compare(rows, "a", "b", "external")["consistent"])
        self.assertEqual(r.compare(rows, "a", "b", "all")["gain"], .5)
        for x in rows:
            if x["rep"] == 1 and x["model"] == "b":
                x["w2"] = 2.1
        self.assertFalse(r.compare(rows, "a", "b", "external")["consistent"])

    def test_launch(self):
        rev = "a"*40
        cmd = followup_command(rev, round5=True)
        self.assertTrue(cmd.strip().endswith(rev+" round5"))
        self.assertIn("round4_finished.json", cmd)
        self.assertNotIn(".npz", cmd)
        self.assertNotIn("KS_ARCHIVE", followup_command(rev, round4=True))


if __name__ == "__main__":
    unittest.main()
