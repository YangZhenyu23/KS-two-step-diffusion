"""Run with python -m unittest scripts.test_decompose_transport (no models or clouds)."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import decompose_transport as D


class TransportTest(unittest.TestCase):
    def test_weighted_translation_and_dilation(self):
        w = np.array([0.75, 0.25])
        x = np.array([[-1., 0.], [3., 0.]])
        row = D.decompose((x, w), (2 * x + [3., 4.], w))
        self.assertAlmostEqual(row["center_sq"], 25)
        self.assertAlmostEqual(row["scale_sq"], 3)
        self.assertAlmostEqual(row["shape_sq"], 0)
        self.assertAlmostEqual(row["variance_ratio"], 4)
        self.assertAlmostEqual(row["w2_squared"], 28)

    def test_shape_and_reconstruction_guard(self):
        w = np.array([0.5, 0.5])
        x = np.array([[-1., 0.], [1., 0.]])
        y = 2 * x[:, ::-1]
        row = D.decompose((x, w), (y, w))
        self.assertAlmostEqual(row["shape_sq"], 4)
        self.assertAlmostEqual(row["scale_sq"], 1)
        self.assertAlmostEqual(row["reconstruction_error"], 0)
        with patch.object(D.E, "solve", return_value={"w2_squared": 1.}):
            with self.assertRaises(ArithmeticError):
                D.decompose((x, w), (y, w))

    def test_shared_grid_and_degenerate_reference(self):
        ref = np.zeros((2, 3))
        mf = np.array([[-1., 0., 0.], [1., 0., 0.]])
        rows = D.score_cell(ref, {"mf": mf, "mf_dp": 100 * mf})
        edges = D.E.shared_edges([ref, mf, 100 * mf], 16)
        expected = D.E.solve(D.E.measure(ref, edges, 16), D.E.measure(mf, edges, 16))
        self.assertAlmostEqual(rows[0]["w2_squared"], expected["w2_squared"])
        for row in rows:
            self.assertIsNone(row["variance_ratio"])
            self.assertEqual(row["shape_sq"], 0)
            row["region"] = "train"
        stats = D.aggregate(rows)["mf"]["train"]
        self.assertAlmostEqual(sum(stats["share"].values()), 1)
        self.assertIsNone(stats["mean"]["variance_ratio"])

    def test_s88_regions(self):
        train = json.loads((D.BASE / "summary_s88.json").read_text(encoding="utf-8"))["train_cells"]
        self.assertEqual(Counter(D.regions(train).values()), {
            "train": 45, "interpolation": 90, "sigma_extrap": 45, "mu_extrap": 15, "corner": 5,
        })


if __name__ == "__main__":
    unittest.main()
