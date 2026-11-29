"""Interruption at an unsaved update must reproduce the uninterrupted run."""
from pathlib import Path
import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits
from fp2d.config import Config
from fp2d.common import seed_for
from fp2d.data import prepare_data
from fp2d.models import make_models
from fp2d.training import train_meanflow, train_corrector, load_checkpoint
from fp2d.cli import compatible_resume_sources, metadata


class Bar:
    def __init__(self, interrupt_at=None):
        self.n = 0
        self.interrupt_at = interrupt_at

    def set_postfix(self, **kw):
        pass

    def update(self, n):
        self.n += n
        if self.n == self.interrupt_at:
            raise KeyboardInterrupt


def fresh(cfg):
    torch.manual_seed(seed_for(cfg.seed,"model_init",cfg.case))
    return make_models(cfg,torch.device("cpu"))


def test_resume_compatibility_requires_both_exact_source_revisions():
    current = metadata(Config(), torch.device("cpu"))["source_sha256"]
    old = dict(current)
    old[str(Path("fp2d/cli.py"))] = "1f3ebe597c4cd9807002e85e076f245d1c43a2659447aa22dc06dc9102acd89e"
    old[str(Path("fp2d/transport.py"))] = "3643009182ba58afc4588ac652056091b8150b24af7ff5069c5240e128e39805"
    assert not compatible_resume_sources(old, current)
    assert compatible_resume_sources(current, current)
    assert not compatible_resume_sources(current, old)
    assert not compatible_resume_sources(dict(old, extra="modified"), current)
    assert not compatible_resume_sources(old, dict(current, extra="modified"))


def test_checkpoint_resume_across_pair_refresh_and_finetuning(tmp_path):
    torch.set_num_threads(2)
    cfg = Config.preset("smoke",case="ou")
    cfg.train_n, cfg.validation_n, cfg.eval_n = 32,32,64
    cfg.mf_batch, cfg.ft_batch, cfg.dp_batch = 8,8,8
    cfg.sinkhorn_epsilon = .2
    uninterrupted = tmp_path/"continuous"
    resumed = tmp_path/"resumed"
    with threadpool_limits(limits=2):
        for out in [uninterrupted,resumed]:
            out.mkdir()
            prepare_data(cfg,out,Bar())
        mf1,dp1 = fresh(cfg)
        train_meanflow(cfg,uninterrupted,mf1,Bar(),"cpu")
        train_corrector(cfg,uninterrupted,mf1,dp1,Bar(),"cpu")
        mf2,dp2 = fresh(cfg)
        # Step 8 is the checkpoint at the MF/FT boundary. Interrupt after the
        # first fine-tuning update, then replay from the saved optimizer state.
        with pytest.raises(KeyboardInterrupt):
            train_meanflow(cfg,resumed,mf2,Bar(interrupt_at=9),"cpu")
        mf2,dp2 = fresh(cfg)
        train_meanflow(cfg,resumed,mf2,Bar(),"cpu",resume=True)
        with pytest.raises(KeyboardInterrupt):
            train_corrector(cfg,resumed,mf2,dp2,Bar(interrupt_at=5),"cpu")
        _,dp2 = fresh(cfg)
        train_corrector(cfg,resumed,mf2,dp2,Bar(),"cpu",resume=True)
        for name in ["mf_last.pt","dp_last.pt"]:
            a = load_checkpoint(uninterrupted/"checkpoints"/name)
            b = load_checkpoint(resumed/"checkpoints"/name)
            assert a["completed"] == b["completed"]
            assert a["history"] == b["history"]
            for k in a["model"]:
                np.testing.assert_array_equal(a["model"][k].numpy(),b["model"][k].numpy())


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("kill", [False, True])
def test_optional_finetuning_in_cli_outputs_and_legends(tmp_path, monkeypatch, skip, kill):
    import json
    import matplotlib.pyplot as plt
    from fp2d import plots
    from fp2d.cli import main

    labels, panel_titles, files = set(), set(), set()
    def observe_figure(fig, path):
        files.add(path.name)
        for ax in fig.axes:
            labels.update(ax.get_legend_handles_labels()[1])
            panel_titles.add(ax.get_title().split(" · ")[0])
        plt.close(fig)
    monkeypatch.setattr(plots, "save", observe_figure)
    args = ["--case", "ou", "--profile", "smoke", "--device", "cpu", "--threads", "1",
            "--no-diagnostics", "--out", str(tmp_path)]
    assert main(args + (["--noft"] if skip else []) + (["--kill"] if kill else [])) == 0
    root = (tmp_path / "killed" if kill else tmp_path) / "ou" / "seed_0"
    phases = {r["phase"] for r in json.loads((root/"meanflow_history.json").read_text())}
    assert ("finetune" in phases) == (not skip)
    for names in (labels, panel_titles):
        assert "MeanFlow" in names
        assert "Two-step" in names
        assert "MF after fine-tuning" not in names
    assert files == {"particles_train.png", "particles_test.png",
                     "distribution_errors.png", "eigenvalues.png"}
    assert not (root / "diagnostics").exists()
    ckpt = root / "checkpoints"
    assert (ckpt / "mf_pre_finetune.pt").exists() == (not skip)
    assert (ckpt / "mf_after_finetune.pt").exists() == (not skip)
    selected = load_checkpoint(ckpt / "mf_selected.pt")
    assert (selected["phase"] == "finetune") == (not skip)

    # Compare the public evaluator to independent checkpoint forwards using
    # the same source. This also detects swapped baseline and Two-step labels.
    from fp2d.evaluate_figures import load_generators
    from fp2d.models import generate
    cfg = Config(**json.loads((root / "config.json").read_text()))
    src = np.random.default_rng(24).normal(size=(32, 2))
    prediction = load_generators(cfg, root, "cpu")(src, 1.)
    mf, dp = fresh(cfg)
    baseline = selected if skip else load_checkpoint(ckpt / "mf_pre_finetune.pt")
    mf.load_state_dict(baseline["state"])
    expected, _ = generate(mf, None, src, 1., "cpu")
    np.testing.assert_allclose(prediction["mf"], expected)
    mf.load_state_dict(selected["state"])
    dp.load_state_dict(load_checkpoint(ckpt / "dp_selected.pt")["state"])
    _, expected = generate(mf, dp, src, 1., "cpu")
    np.testing.assert_allclose(prediction["dp"], expected)
