"""CPU-only feature, checkpoint and protocol checks. No optimizer steps."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from fullscale.grid import Config, MU_GRID, SIGMA_GRID
from fullscale.model import CONDITION_STATS, TwoParamMeanflow, encode_condition, sample_two_param
from fullscale.train import _save, load_two
from scripts import cloud_conditioning as queue


class ConditioningChecks(unittest.TestCase):
    def test_grid_population(self):
        for mode in CONDITION_STATS:
            for col in encode_condition(SIGMA_GRID, MU_GRID, mode, dtype=torch.float64):
                self.assertAlmostEqual(float(col.mean()), 0., places=12)
                self.assertAlmostEqual(float(col.std(unbiased=False)), 1., places=12)

    def test_legacy_and_physical(self):
        s, m = encode_condition(10., 1., "log10_norm", dtype=torch.float64)
        self.assertAlmostEqual(float(s), (1 - 1.6505) / 0.4046)
        self.assertEqual(float(m), 0.)
        _, g = encode_condition(10., [1., 4., 9.], "physical_zscore", dtype=torch.float64)
        self.assertAlmostEqual(float(g[2]-g[1]), float(g[1]-g[0]))

    def test_reload(self):
        cells, _ = queue.split()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mf_two_param.pt"
            for mode in ("log10", "log10_norm", "unit01", *CONDITION_STATS):
                model = TwoParamMeanflow(conditioning=mode).eval()
                _save(path, model, cells, Config(), queue.STEPS, 88)
                restored, meta = load_two(path, "cpu")
                self.assertEqual(restored.conditioning, mode)
                for steps in (1, 2):
                    args = (torch.zeros(3, 3), 50., .1, steps)
                    torch.testing.assert_close(sample_two_param(model, *args),
                                               sample_two_param(restored, *args))
                if mode in CONDITION_STATS:
                    meta["architecture"]["conditioning_stats"]["mean"][0] += 1
                    torch.save(meta, path)
                    with self.assertRaises(ValueError):
                        load_two(path, "cpu")

    def test_heldout_identity(self):
        cells, held = queue.split()
        self.assertEqual((len(cells), len(held)), (40, 160))
        score = dict(design="lhs", seed=88, kind="mf", mean_w2=.1, n_held_out=160,
                     rows=[dict(key=k, w2=.1) for k in held])
        self.assertAlmostEqual(queue.check_score(score, "lhs", 88, held), .1)
        score["rows"][0] = score["rows"][1]
        with self.assertRaises(ValueError):
            queue.check_score(score, "lhs", 88, held)
        self.assertFalse(queue.compare([.10342, .11180, .09985],
                                       [.09430, .09706, .09661])["passed"])

    def test_completed_runs_not_retrained(self):
        cells, held = queue.split()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "heldout.json"
            split.write_text(json.dumps([c.meta() for c in queue.G.full_grid() if c.key in held]))
            verdict = root / "normalization_verdict.json"
            prior = dict(held_out=160, log10=[.1] * 3, log10_norm={"means": [.1] * 3},
                         unit01={"means": [.1] * 3})
            verdict.write_text(json.dumps(prior))
            for arm in (*queue.BASE, *queue.NEW):
                for seed in queue.SEEDS:
                    folder = root / arm / f"seed{seed}"
                    folder.mkdir(parents=True)
                    (folder / "mf_two_param.pt").touch()
                    (folder / queue.SCORE).write_text(json.dumps(dict(
                        design=arm, seed=seed, kind="mf", mean_w2=.1, n_held_out=len(held),
                        rows=[dict(key=k, w2=.1) for k in held])))
            with (patch.object(queue, "HELD", split), patch.object(queue, "RUNS", root),
                  patch.object(queue.exp, "OUT", root), patch.object(queue, "check_run"),
                  patch("fullscale.train.train_two_param") as train, patch.object(queue.exp, "cmd_score") as score):
                queue.run(cells, held, 1, queue.NEW)
                prior["log10"][0] = .9
                verdict.write_text(json.dumps(prior))
                with self.assertRaisesRegex(ValueError, "stored verdict"):
                    queue.run(cells, held, 1, queue.NEW)
                train.assert_not_called()
                score.assert_not_called()
                self.assertIn("physical_vs_zscore", queue.read(root / "physical_zscore_report.json"))


if __name__ == "__main__":
    unittest.main()
