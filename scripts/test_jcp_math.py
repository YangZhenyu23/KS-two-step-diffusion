"""Small CPU checks for the mathematical identities in the JCP manuscript."""
from pathlib import Path
import json
import unittest

import numpy as np

from fullscale import scale_shape
from scripts import cloud_overnight as solver
from scripts.cloud_round3 import oracle


class ManuscriptMath(unittest.TestCase):
    def test_shear_moments_without_interaction(self):
        # Reflect the axial coordinate and its noise to cancel the sample
        # cross moment exactly. Compare with the sample, not population, b.
        rng = np.random.default_rng(701)
        half = rng.normal(size=(9, 3))
        half *= rng.uniform(size=(9, 1))**(1/3) / np.linalg.norm(half, axis=1, keepdims=True)
        reflect = np.array([-1., 1., 1.])
        x = np.vstack([half, half*reflect])
        z = np.array([np.vstack([v, v*reflect]) for v in rng.normal(size=(4, 9, 3))])
        dt, mu, sigma = .005, 1.15, 185.
        free_path = np.concatenate([x[None], x + np.sqrt(2*mu*dt)*z.cumsum(axis=0)])
        exposure = np.exp(-(free_path[:-1, :, 1:]**2).sum(axis=2)).mean(axis=0)
        terminal = solver.simulate_with_noise(x, sigma, mu, z, chi=0, dt=dt, device="cpu")
        length = sigma*dt*len(z)
        self.assertAlmostEqual(terminal[:, 0].mean(dtype=float), length*exposure.mean(), places=6)
        expected = free_path[-1].var(axis=0).sum() + length**2*exposure.var()
        self.assertAlmostEqual(terminal.var(axis=0, dtype=float).sum(), expected, places=6)

    def test_pair_cancellation_after_advection(self):
        rng = np.random.default_rng(710)
        x = rng.normal(size=(17, 3))
        x[1] = x[0]  # the zero-force convention also covers distinct coincident particles
        z = rng.normal(size=x.shape)
        sigma, mu, dt = 85., 3.35, .005
        y = solver.simulate_with_noise(x, sigma, mu, [z], dt=dt, device="cpu", chunk=3)
        expected = x.mean(0) + np.sqrt(2*mu*dt)*z.mean(0)
        expected[0] += sigma*dt*np.exp(-(x[:, 1:]**2).sum(1)).mean()
        np.testing.assert_allclose(y.mean(0, dtype=float), expected, atol=1e-7, rtol=0)

    def test_orthogonal_and_identical_shapes(self):
        # Orthogonal unit supports force gamma=0 for EVERY coupling.
        x = np.array([[-1., 0., 0.], [1., 0., 0.]])
        target = np.array([2., 3., 4.]) + 3*x
        for raw, h, radius, minimum in [(x, 0., 3., 0.), (x[:, [1, 0, 2]], 2., 0., 3.)]:
            scores = oracle(target, raw, 2*raw + 1)
            self.assertAlmostEqual(scores["unit_shape"]**2, h)
            self.assertAlmostEqual(scores["optimal_radius"], radius)
            self.assertAlmostEqual(scores["optimal"], minimum)
            excess = scores["calibrated"]**2 - minimum**2
            self.assertAlmostEqual(excess, scores["center_sq"] + (2-radius)**2)

    def test_radius_prior_and_fitted_limits(self):
        path = Path(__file__).resolve().parents[1]/"results/fullscale/round2_v1/calibration.json"
        coeff = np.asarray(json.loads(path.read_text(encoding="utf8"))["physics"]["coefficients"])
        self.assertTrue((coeff[3:, 0] < 0).all())
        np.testing.assert_allclose(coeff[:3, 3]+coeff[3:, 3], [-.00329, -.00219, .00828],
                                   atol=5e-6, rtol=0)
        features, b = scale_shape.features(185., 1.15)
        self.assertAlmostEqual(b*b, .6 + 6*1.15*.02)
        s, eta = 185*.02, 6*1.15*.02/(b*b)
        np.testing.assert_allclose(features, [1, s, s*s, eta, s*eta, s*s*eta])
        # u=1-v^2 removes the square-root endpoint in the axial integral.
        nodes, weights = np.polynomial.legendre.leggauss(32)
        v = (nodes + 1)/2
        self.assertAlmostEqual(1.5*weights @ (v*v*np.exp(v*v-1)), .69288073963084, places=12)


if __name__ == "__main__":
    unittest.main()
