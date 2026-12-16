"""CPU-only unit tests for sixth-round multi-fidelity refitting, projections and attractive KS."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fullscale import model, scale_shape as ss
from scripts import cloud_round6 as r6
from scripts import pull_round6
from scripts.dp_two_param import TwoParamCorrector
from scripts.launch_research import followup_command


class Round6Tests(unittest.TestCase):
    def test_balanced_attractive_subset(self):
        design = r6.t.metrics.design()
        sub = r6.attractive_subset(design)
        self.assertEqual(len(sub), 16)
        for zone in r6.old.ZONES_4:
            self.assertEqual(sum(p["region"] == zone for p in sub), 4)

    def test_fixed_shape_score_matches_exact_ot(self):
        rng = np.random.default_rng(19)
        ref = rng.normal(loc=[2.0, 0.0, 0.0], scale=1.2, size=(28, 3)).astype(np.float32)
        raw = rng.normal(loc=[1.7, 0.1, -0.1], scale=0.9, size=(28, 3)).astype(np.float32)
        u = (raw - raw.mean(0)) / np.sqrt(np.mean(np.sum((raw - raw.mean(0)) ** 2, axis=1)))
        b4 = (np.array([2.1, 0.0, 0.0]) + 1.15 * u).astype(np.float32)
        b16 = (np.array([1.98, 0.0, 0.0]) + 1.18 * u).astype(np.float32)
        base = r6.t.oracle(ref, raw, b4)
        sc16 = r6.fixed_shape_score(ref, b16, base["unit_shape"], check_ot=True)
        self.assertAlmostEqual(sc16["gap"], sc16["center_sq"] + sc16["scale_opt_sq"], places=10)
        self.assertAlmostEqual(sc16["optimal"], base["optimal"], places=12)

    def test_multifidelity_scoring_and_summary(self):
        rng = np.random.default_rng(31)
        refs = tuple(rng.normal(loc=[2.2 - 0.1 * k, 0.0, 0.0], scale=1.1, size=(25, 3)).astype(np.float32)
                     for k in range(3))
        raw = (refs[0] + 0.08).astype(np.float32)
        u = (raw - raw.mean(0)) / np.sqrt(np.mean(np.sum((raw - raw.mean(0)) ** 2, axis=1)))
        preds = {
            "direct": raw,
            "cal_b4": (refs[0].mean(0) + np.array([0.12, 0.0, 0.0]) + 1.1 * u).astype(np.float32),
            "cal_b16": (refs[2].mean(0) + 1.1 * u).astype(np.float32),
            "cal_b4_quad": (refs[0].mean(0) + np.array([0.08, 0.0, 0.0]) + 1.1 * u).astype(np.float32),
            "cal_b16_quad": (refs[2].mean(0) + np.array([0.01, 0.0, 0.0]) + 1.1 * u).astype(np.float32),
        }
        edges = r6.t.common_edges(refs, {88: preds})
        draw_rng = np.random.default_rng(77)
        draws = [(draw_rng.choice(25, 18, replace=False),
                  draw_rng.choice(25, 18, replace=False)) for _ in range(3)]
        past = {(lv, n): r6.t.oracle(ref[a], preds["direct"][b], preds["cal_b4"][b])
                for lv, ref in zip(r6.r4.LEVELS, refs) for n, (a, b) in enumerate(draws)}
        all_rows = []
        for region in ("sigma_extrap", "corner"):
            for seed in r6.SEEDS:
                for rep in (0, 1):
                    meta = dict(key=f"{region}_{rep}", sigma=215.0, mu=14.2,
                                region=region, rep=rep, seed=seed)
                    rows = r6.score_multifidelity_seed(meta, refs, preds, edges, past, 77, m=18)
                    self.assertEqual(len(rows), 12)
                    all_rows.extend(rows)
        summary = r6.summarize_multifidelity(all_rows)
        self.assertTrue(summary["decision"]["b16_restores_positive_joint_16step_gain"])
        q_oracle = summary["oracle_16step"]["corner"]
        self.assertLess(q_oracle["cal_b16"]["center_sq"], q_oracle["cal_b4"]["center_sq"])

    def test_projection_record_and_attractive_pipeline(self):
        rng = np.random.default_rng(42)
        coarse = rng.normal(loc=[2.5, 0.0, 0.0], scale=0.6, size=(40, 3)).astype(np.float32)
        quarter = (coarse - np.array([0.1, 0.0, 0.0], dtype=np.float32))
        p = dict(key="r2_35", region="corner", sigma=215.0, mu=14.2)
        rec = r6.build_projection_record(
            p, coarse, quarter, coarse + 0.05, quarter + 0.02, coarse, quarter + 0.01,
            {"mf88": "a", "dp88": "b"},
        )
        self.assertEqual(rec["n"], 40)
        self.assertEqual(len(rec["scores"]), 5)
        self.assertEqual(sum(rec["coarse_reference"]["axial_counts"]), 40)

        # Verify data_dir support in train_two_param on tiny CPU clouds
        cells = [c for c in r6.G.full_grid() if c.i < 3 and c.j in (0, 4)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir = root / "data/clouds"
            cdir.mkdir(parents=True)
            init = rng.normal(size=(20, 3)).astype(np.float32)
            for c in cells:
                r6.old._save_cloud(cdir / f"{c.key}.npz", init, init + 0.1 * (c.i + 1),
                                   {"noise_seed": 88})
            from fullscale.train import train_two_param, load_two
            out = train_two_param(cells, r6.G.Config(n_train=20, device="cpu", chi=-r6.G.CHI),
                                  root / "model", steps=4, batch_size=8, seed=88,
                                  data_dir=root / "data")
            loaded, info = load_two(Path(out["checkpoint"]), "cpu")
            self.assertEqual(info["step"], 4)
            self.assertEqual(loaded.conditioning, "log10")

    def test_launch_command(self):
        rev = "6" * 40
        cmd = followup_command(rev, round6=True)
        self.assertTrue(cmd.strip().endswith(rev + " round6"))

    def test_pull_round6_verify_and_extract(self):
        import io
        import json
        import tarfile

        payloads = {name: f"sample:{name}\n".encode("utf8")
                    for name in pull_round6.EXPECTED_FILES}
        done = {
            "complete": True,
            "protocol": "p" * 64,
            "decision": {"multifidelity": {}, "attractive": {}},
            "files": {k: pull_round6.sha256_bytes(v) for k, v in payloads.items()},
        }
        all_files = {"round6_finished.json": json.dumps(done).encode("utf8"), **payloads}

        def build_tar(mapping):
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                for rel, raw in mapping.items():
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(raw)
                    tf.addfile(info, io.BytesIO(raw))
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "round6_v1"
            raw_dir = Path(tmp) / "raw_round6"
            out = pull_round6.verify_and_extract(build_tar(all_files), dest, raw_dir)
            self.assertEqual(out["protocol"], "p" * 64)
            for rel, raw in all_files.items():
                self.assertEqual((dest / rel).read_bytes(), raw)
                self.assertEqual((raw_dir / rel).read_bytes(), raw)

            bad = dict(all_files)
            bad["plan.json"] = b"tampered"
            with self.assertRaises(ValueError):
                pull_round6.verify_and_extract(build_tar(bad), dest, None)


if __name__ == "__main__":
    unittest.main()
