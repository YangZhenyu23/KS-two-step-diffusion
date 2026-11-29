import ast
from pathlib import Path
import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits
from fp2d.config import Config
from fp2d.common import rng_for
from fp2d.physics import (D, condition, covariance_ou, to_q, to_x, potential_q,
                         gradient_q, sample_equilibrium, marginal_table, physical_step)
from fp2d.spectral import estimate_spectrum, fv_eigensystem, features
from fp2d.transport import sinkhorn_divergence, paired_cloud
from fp2d.metrics import histogram_w2
from fp2d.models import MeanFlow, Corrector, time_pairs
from fp2d.training import select_corrector, candidate, save_checkpoint, load_checkpoint, balanced_condition


@pytest.fixture(autouse=True)
def limit_threads():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        yield


def test_scalar_transform_and_split_independence():
    cfg = Config()
    cfg.validate()
    assert [len(cfg.train_a), len(cfg.validation_a), len(cfg.interpolation_a), len(cfg.extrapolation_a)] == [8, 4, 7, 3]
    np.testing.assert_allclose(condition([.25, 1., 4.]), [-1, 0, 1], atol=1e-15)
    assert condition(.2) < -1 and condition(5) > 1
    assert not np.array_equal(rng_for(0, "train").normal(size=10), rng_for(0, "test").normal(size=10))
    for phase in ["meanflow", "finetune", "deepparticle"]:
        assert sorted(balanced_condition(cfg, phase, i) for i in range(8)) == list(range(8))


def test_ou_covariance_and_nonzero_rates():
    x = sample_equilibrium("ou", 1.2, 150000, np.random.default_rng(9))
    assert x.shape == (150000, 2)
    np.testing.assert_allclose(np.cov(x.T), covariance_ou(1.2), rtol=.02, atol=.001)
    estimate = estimate_spectrum(x, "ou")
    assert estimate["rank"] == 9
    np.testing.assert_allclose(estimate["rates"], [1.2, 2.4, 3.6], rtol=.04)
    assert abs(estimate["rates"][0]/1.2-1) < .02
    assert np.all(estimate["signed_eigenvalues"] < 0)
    ref = fv_eigensystem(1.2, 96, case="ou")
    assert abs(ref["zero_rate"]) < 1e-7
    np.testing.assert_allclose(ref["rates"], [1.2, 2.4, 3.6], rtol=.01)


def test_equilibrium_doublewell_and_gradient():
    x = sample_equilibrium("doublewell", 1.2, 100000, np.random.default_rng(5))
    q = to_q(x)
    np.testing.assert_allclose(to_x(q), x, atol=1e-14)
    assert abs(np.mean(q[:, 0] > 0)-.5) < .01
    residual = q[:, 1]-.5*q[:, 0]
    assert abs(residual.var()/(D/(2*1.2))-1) < .02
    meta = marginal_table(1.2)[2]
    assert meta["omitted_tail_bound"] < 1e-10 and meta["cdf_refinement_change"] < 1e-8
    z = q[:12]
    eps = 1e-6
    finite = np.column_stack([(potential_q(z+eps*np.eye(2)[d],1.2,"doublewell")-
                              potential_q(z-eps*np.eye(2)[d],1.2,"doublewell"))/(2*eps) for d in range(2)])
    np.testing.assert_allclose(gradient_q(z,1.2,"doublewell"), finite, rtol=1e-6, atol=1e-7)
    sp = estimate_spectrum(x,"doublewell")
    ref = fv_eigensystem(1.2,96)
    assert abs(sp["rates"][0]/ref["rates"][0]-1) < .05


def test_feature_gradients_are_physical_xy():
    x = np.random.default_rng(5).normal(size=(6,2))
    f,g = features(x,"doublewell",grid=3)
    for d in range(2):
        eps = np.eye(2)[d]*1e-6
        numerical = (features(x+eps,"doublewell",3)[0]-features(x-eps,"doublewell",3)[0])/(2e-6)
        np.testing.assert_allclose(g[:,:,d], numerical, rtol=1e-5, atol=1e-7)


def test_physical_noise_and_implicit_residual():
    q = np.zeros((150000,2))
    dt, a = .002, 1.3
    y = physical_step(q,a,dt,np.random.default_rng(2),"ou")
    expected = D/(a*np.array([1,4]))*(-np.expm1(-2*a*np.array([1,4])*dt))
    np.testing.assert_allclose(y.var(axis=0),expected,rtol=.015)
    q = np.random.default_rng(8).normal(size=(20,2))*3
    noise = np.random.default_rng(4).normal(size=q.shape)
    y = physical_step(q,a,dt,np.random.default_rng(4),"doublewell")
    np.testing.assert_allclose(y+dt*gradient_q(y,a,"doublewell"),q+np.sqrt(2*D*dt)*noise,atol=1e-10)


def test_sinkhorn_convention_and_envelope_gradient():
    cfg = Config(sinkhorn_epsilon=.2, sinkhorn_tolerance=1e-9)
    x = torch.tensor([[-.3,.1],[.2,-.2],[.5,.4]],dtype=torch.float64,requires_grad=True)
    y = x.detach()+torch.tensor([.7,-.2])
    loss,stats = sinkhorn_divergence(x,y,cfg)
    assert abs(loss.item()-(.7**2+.2**2)) < 1e-6
    assert stats["sinkhorn_residual"] < cfg.sinkhorn_tolerance
    loss.backward()
    np.testing.assert_allclose(x.grad.sum(0).numpy(),[-1.4,.4],atol=1e-5)
    zero,_ = sinkhorn_divergence(x,x,cfg)
    assert abs(zero.item()) < 1e-12
    # Check one individual derivative, not only translation-invariant sums.
    delta = torch.zeros_like(x);delta[0,0] = 1e-5
    plus,_ = sinkhorn_divergence(x.detach()+delta,y,cfg)
    minus,_ = sinkhorn_divergence(x.detach()-delta,y,cfg)
    assert abs((plus-minus).item()/2e-5-x.grad[0,0].item()) < 1e-4


def test_pairing_and_raw_euclidean_metric():
    target = np.random.default_rng(5).normal(size=(64,2)).astype(np.float32)
    source,paired = paired_cloud(target,0,"ou",1.,0,chunk=16)
    assert source.shape == paired.shape == (64,2)
    assert sorted(map(tuple,paired)) == sorted(map(tuple,target))
    assert not np.array_equal(source,paired)
    assert histogram_w2(target,target,24,5) == 0
    with pytest.raises(ValueError,match="overflow"):
        histogram_w2(target+100,target,24,5)
    with pytest.raises(ValueError,match="Native 2D"):
        to_q(np.zeros((12,3)))


def test_accelerated_sinkhorn_saves_only_point_gradients():
    cfg = Config(sinkhorn_epsilon=.1, sinkhorn_initial_iters=1)
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(24, 2, dtype=torch.float64, generator=generator, requires_grad=True)
    y = torch.randn(24, 2, dtype=torch.float64, generator=generator, requires_grad=True)
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        loss, stats = sinkhorn_divergence(x, y, cfg)
        loss.backward()
    assert stats["sinkhorn_dual_accelerations"] > 0
    assert stats["sinkhorn_residual"] <= cfg.sinkhorn_tolerance
    assert saved_shapes and set(saved_shapes) == {(24, 2)}
    matching_translation = 2 * (x.detach().mean(0) - y.detach().mean(0))
    torch.testing.assert_close(x.grad.sum(0), matching_translation, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(y.grad.sum(0), -matching_translation, atol=1e-4, rtol=1e-4)


def test_time_sampler_identity_fallback_and_save_reload(tmp_path):
    r,t = time_pairs(64,"cpu",torch.Generator().manual_seed(2))
    assert int((r==t).sum()) == 32
    assert torch.all(r<=t) and torch.all(r>0) and torch.all(t<1)
    identity = candidate({},.2,"identity",0)
    worse = candidate({},.3,"trained",10)
    better = candidate({},.1,"trained",20)
    assert select_corrector(identity,worse) == (identity,False)
    assert select_corrector(identity,better) == (better,True)
    torch.manual_seed(7)
    mf,dp = MeanFlow(),Corrector()
    x,c = torch.randn(10,2),torch.zeros(10,1)
    np.testing.assert_array_equal(dp(x,c).detach().numpy(),x.numpy())
    expected = mf.sample(x,c).detach().numpy()
    path = tmp_path/"mf.pt"
    save_checkpoint(path,{"state":mf.state_dict()})
    other = MeanFlow();other.load_state_dict(load_checkpoint(path)["state"])
    np.testing.assert_array_equal(other.sample(x,c).detach().numpy(),expected)


def test_three_training_stage_bars():
    path = Path(__file__).resolve().parents[1] / "fp2d" / "cli.py"
    tree = ast.parse(path.read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "tqdm"]
    assert len(calls) == 3


@pytest.mark.parametrize("a", [.2, 1., 4., 5.])
def test_killed_doublewell_basin_ratio_and_principal_rate(a):
    from fp2d.qsd import target_for
    from fp2d.spectral import ensemble_rate
    cfg = Config(case="doublewell", kill=True, qsd_mesh=88)
    x = target_for(cfg, a).sample(40000, rng_for(7, "well_balance", a))
    n_right = (to_q(x)[:, 0] > 0).sum()
    assert .25 < n_right / (len(x) - n_right) < 1/3
    expected = fv_eigensystem(a, 96, cfg.truth_box, kill=True)["rates"][0]
    assert ensemble_rate(x, cfg, a) == pytest.approx(expected, rel=.02)


def test_killed_ou_rate():
    from fp2d.qsd import target_for
    from fp2d.spectral import ensemble_rate, truth_reference
    cfg, a = Config(case="ou", kill=True), 1.2
    target = target_for(cfg, a)
    x = target.sample(80000, rng_for(3, "killed_ou"))
    np.testing.assert_allclose(np.cov(x.T), target.covariance, rtol=.025)
    exact = truth_reference("ou", a, cfg)["rates"][0]
    assert ensemble_rate(x, cfg, a) == pytest.approx(exact, rel=.02)
    assert fv_eigensystem(a, 96, case="ou", kill=True)["rates"][0] == pytest.approx(exact, rel=.01)
