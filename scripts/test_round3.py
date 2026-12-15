"""Small numerical and scheduling checks for T1–T4. No GPU or training."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import cloud_round3 as t
from scripts.launch_research import followup_command
from fullscale import scale_shape as ss
from fullscale.model import TwoParamMeanflow


class Round3(unittest.TestCase):
    @patch("builtins.print")
    def test_full_audit_and_bad_detail(self, _print):
        with tempfile.TemporaryDirectory() as tmp, patch.object(t,"OUT",Path(tmp)/"third"), \
                patch.object(t.prev,"OUT",Path(tmp)/"second"):
            design = t.metrics.design()
            folder = t.prev.OUT / "factorial36"
            rows = []
            for p in design:
                for rep in (0,1):
                    group = []
                    for seed in t.old.SEEDS_5:
                        for arm in t.metrics.MF + (t.metrics.DP if seed in t.old.SEEDS_3 else ()):
                            w = .6 if arm == "calibrated" and p["region"]=="sigma_extrap" else .8
                            group.append(dict(key=p["key"],region=p["region"],sigma=p["sigma"],mu=p["mu"],
                                              seed=seed,rep=rep,model=arm,w2=w,shape_sq=w*w,center_sq=0.,
                                              scale_sq=0.,unit_shape_w2=w))
                    t.write(folder/f"{p['key']}_{rep}.json",dict(rows=group,sha256=t.prev.digest(group),
                                                                  protocol=t.R2_PROTOCOL))
                    rows.extend(group)
            t.E.write_csv(folder/"detail.csv",rows)
            for name in ("r3_latency","r5_sensitivity"):
                t.write(t.prev.OUT/f"{name}.json",{})
            done = dict(regional=t.metrics.regional_test(rows),external=t.metrics.overview(t.metrics.summarize(rows)))
            done["external"] = {k:v["external"] for k,v in done["external"].items()}
            t.audit(design,done)
            self.assertAlmostEqual(t.read(t.OUT/"t1_audit.json")["regional"]["pooled"]["D"],.25)
            t.E.write_csv(folder/"detail.csv",rows[:-1])
            with self.assertRaises(ValueError):
                t.audit(design,done)

    def test_launch(self):
        rev = "1"*40
        command = followup_command(rev, round3=True)
        self.assertTrue(command.strip().endswith(rev+" round3"))
        self.assertIn("factorial36/detail.csv",command)
        self.assertNotIn("*.npz",command)
        self.assertNotIn("KS_ARCHIVE",followup_command(rev,round2=True))

    def test_same_brownian_path(self):
        from fullscale.generate import simulate
        initial = np.random.default_rng(21).normal(size=(20,3)).astype(np.float32)
        noise, fine = t.split_noise(initial.shape,3000048,5000012)
        np.testing.assert_allclose(np.array(fine).reshape(4,2,20,3).sum(1)/np.sqrt(2),noise,atol=1e-14)
        from types import SimpleNamespace
        ref = simulate(initial,SimpleNamespace(sigma=185.,mu=8.3),t.G.Config(device="cpu"),3000048)
        replay = t.old.simulate_with_noise(initial,185.,8.3,noise,device="cpu",chunk=8)
        np.testing.assert_allclose(ref,replay,rtol=1e-6,atol=1e-6)

    def test_oracle_against_exact_ot(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(50,3))
        y = rng.normal(size=(50,3)) * 2
        p = .8*x+1.1
        result = t.oracle(y,x,p)
        c,r = t.moments(y)
        m,a = t.moments(x)
        w = np.full(len(x),1./len(x))
        for key,z in (("direct",x),("calibrated",p),("true_moments",c+(x-m)*r/a),
                      ("optimal",c+(x-m)*result["optimal_radius"]/a)):
            self.assertAlmostEqual(t.E.solve((y,w),(z,w))["w2"],result[key],places=9)
            self.assertLessEqual(result["optimal"],result[key]+1e-10)
        with self.assertRaises(ValueError):
            t.oracle(y,x,y.copy())

    def test_crossed_radii(self):
        cells = [c for c in t.G.full_grid() if c.i < 15 and c.j in (0,4,8)]
        radii = np.array([ss.features(c.sigma,c.mu)[1] for c in cells])
        spec = t.regressions(cells,np.zeros((45,3)),radii)
        source = np.random.default_rng(83).normal(size=(64,3)).astype(np.float32)
        row = t.metrics.design()[-1]
        clouds = t.draw(TwoParamMeanflow().eval(),source,row,spec)
        self.assertEqual(set(clouds),set(t.ARMS))
        for arm in ("log_res","log_res_fixed","calibrated"):
            self.assertAlmostEqual(t.moments(clouds[arm])[1],ss.features(215.,14.2)[1],places=5)
        self.assertAlmostEqual(t.moments(clouds["log_abs_fixed"])[1],t.moments(clouds["log_abs"])[1],places=5)

    @patch("builtins.print")
    def test_tiny_queue(self,_print):
        rng = np.random.default_rng(88)
        x,y = [rng.normal(size=(40,3)).astype(np.float32) for _ in range(2)]
        cells = t.G.full_grid()[:45]
        fit = t.regressions(cells,np.zeros((45,3)),np.ones(45))
        mf = TwoParamMeanflow().eval()
        models = {s:mf for s in t.old.SEEDS_5}
        design = [t.metrics.design()[i] for i in (0,3,18,21)]
        score = t.score_pair
        with tempfile.TemporaryDirectory() as tmp, patch.object(t,"OUT",Path(tmp)), \
                patch.object(t,"cloud",return_value=(x,y)), patch.object(t,"fine_reference",return_value=y+.1), \
                patch.object(t,"score_pair",side_effect=lambda *args:score(*args,m=20)), ThreadPoolExecutor(1) as pool:
            args = pool,design,models,fit,{},"tiny"
            cross = t.run_stage(*args,False)
            self.assertEqual(len(cross),8*5*7)
            t.write(Path(tmp)/"result.json",t.report_t2(cross))
            rows = t.run_stage(*args,True)
            self.assertEqual(len(rows),4*3*8)
            self.assertEqual(rows,t.run_stage(*args,True))
            self.assertEqual(len(t.paired_report(rows)["sensitivity"]),4)
            with self.assertRaises(ValueError):
                t.run_stage(*args[:-1],"other",True)


if __name__ == "__main__":
    unittest.main()
