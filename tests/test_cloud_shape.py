"""No training or SSH: check output transforms, frozen results and queue routing."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fullscale import grid as G, scale_shape as ss
from fullscale.model import TwoParamMeanflow, sample_two_param
from fullscale.train import load_two, _save
from scripts import cloud_live, cloud_shape, launch_research, review_wave


class ShapeTests(unittest.TestCase):
    def test_central_total_rms(self):
        x = torch.tensor([[[1., 0., 0.], [1., 4., 0.]]])
        z, m, r = ss.normalize(x)
        self.assertEqual(r.item(), 2.)
        torch.testing.assert_close(z * r[:, None, None] + m[:, None], x)
        with self.assertRaises(ValueError):
            ss.normalize(torch.ones_like(x))

    def test_restored_checkpoint(self):
        cells = [G.Cell(0, 0)]
        coeff = [[1., 2., 3., 0.]] + [[0.] * 4] * 5
        model = TwoParamMeanflow().eval()
        x = torch.zeros(4, 3)
        spec = {"cells": [cells[0].key], "version": ss.VERSION, "T": G.FINAL_TIME,
                "R0": G.R0, "coefficients": coeff}
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "shape.pt"
            model.moment_spec = spec
            _save(ckpt, model, cells, G.Config(), 1, 88)
            restored, _ = load_two(ckpt, "cpu")
            del model.moment_spec
            for steps in (1, 2):
                raw = sample_two_param(model, x, 90., 10., steps)
                expected = raw * np.sqrt(1.8) + torch.tensor([1., 2., 3.])
                torch.testing.assert_close(sample_two_param(restored, x, 90., 10., steps), expected)

    def test_frozen_gate(self):
        with patch.object(cloud_shape.queue, "read", side_effect=[{}, {}, {"train_cells": []}]), \
                patch.object(cloud_shape, "review", return_value={
                    "models": {"mf": {"mu_extrap": {"share": {"scale_sq": .19}}}}}):
            with self.assertRaisesRegex(ValueError, "20%"):
                cloud_shape.manifest()

    def test_ideal_moment_bound(self):
        row = dict(model="mf", region="test", ref_rms=2., pred_rms=1., shape_sq=0., w2=1.)
        self.assertEqual(review_wave.oracle([row])["mf"]["test"]["max_gain"], 1.)
        row.update(shape_sq=2., w2=np.sqrt(3.))
        self.assertAlmostEqual(review_wave.oracle([row])["mf"]["test"]["max_gain"], 0.)

    def test_p5_no_previous_training(self):
        self.assertIn("cloud_live.py --start --p5", launch_research.live_command("a"*40, True))
        with (patch.object(cloud_live.subprocess, "run") as run,
              patch.object(cloud_live.os, "chdir"), patch.dict(cloud_live.os.environ)):
            self.assertEqual(cloud_live.wave(p5=True), 0)
            run.assert_called_once()
            self.assertIn("scripts/cloud_shape.py", run.call_args.args[0])
